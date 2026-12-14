# -*- coding: utf-8 -*-
"""pubfig —— 论文图（publication figure）辅助库，只依赖 matplotlib + numpy。

    import pubfig as pf
    pf.setup("nature")                       # 期刊样式：字体、字号、线宽、配色、导出参数
    fig, ax = pf.figure("single", aspect=0.75)   # 物理尺寸 = 期刊栏宽
    ...                                      # 正常用 matplotlib 画
    pf.check(fig)                            # 自检：尺寸、字号、重叠、裁切、缺字、配色
    pf.save(fig, "fig1")                     # 导出 PDF + SVG + 600 dpi PNG

主要接口：
    setup(venue, family, size)      应用样式，返回实际解析到的字体等信息
    figure(width, height, aspect, nrows, ncols)   按栏宽建图
    mosaic(layout, width, height)   不规则多面板
    fontsize(delta)                 基准字号 + delta，不低于期刊下限（次要文字用 pf.fontsize(-1)）
    panel_labels(axes)              面板编号 a/b/c，自动对齐
    label_lines(ax)                 在线的末端直接标注，代替图例
    significance(ax, x1, x2, y, s)  显著性括号
    tint(color, f) / shade(color, f)  把颜色调浅（柱子填充、置信带）/ 调深（彩色文字）
    fix_cjk_math(fig)               修复"中文 + $公式$"混排缺字（check/save 会自动调用）
    placeholder_mark(fig)           给占位数据图打水印
    check(fig)                      自检，返回问题列表
    save(fig, stem, formats)        导出并核对字体嵌入
    COLORS / GRAY / LIGHT_GRAY / MARKERS / LINESTYLES / SEQ_CMAP / DIV_CMAP
"""
from __future__ import annotations

import glob
import logging
import os
import re
import sys
import warnings
from itertools import combinations

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib import font_manager as fm
from matplotlib.colors import to_hex, to_rgb

__all__ = [
    "setup", "figure", "mosaic", "width_mm", "panel_labels", "label_lines",
    "significance", "tint", "shade", "placeholder_mark", "fix_cjk_math", "check", "save", "info",
    "fontsize", "color_distance",
    "COLORS", "GRAY", "LIGHT_GRAY", "MARKERS", "LINESTYLES", "SEQ_CMAP",
    "DIV_CMAP", "VENUES", "MM",
]

MM = 1 / 25.4  # 毫米 -> 英寸


def _say(*args):
    """print 的安全版本：终端编码写不出中文（例如被重定向到 cp1252）时不报错，用 ? 代替。"""
    s = " ".join(str(a) for a in args)
    try:
        print(s)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        print(s.encode(enc, "replace").decode(enc))

# ---------------------------------------------------------------------------
# 配色
# ---------------------------------------------------------------------------
# Okabe–Ito 色盲友好色板的 6 个核心色。顺序固定：第 1 个系列永远是蓝色，
# 第 2 个永远是朱红……不要按数值大小或排名重新分配颜色。
# 两两之间在红绿色弱模拟下的色差已校验过（最差一对是 紫红↔蓝绿，
# 所以系列 >= 4 个时请同时用标记或线型做冗余编码）。
COLORS = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#56B4E9", "#CC79A7"]
# 中性色。基线/对照组用深灰：中灰（#7F7F7F–#999999）在红绿色弱下会和上面的
# 蓝绿、紫红混成一团（色差只有 2–3），深灰 #4D4D4D 对 6 个色都保持 > 16。
GRAY = "#4D4D4D"        # 基线 / 对照组 / 参考线
LIGHT_GRAY = "#BFBFBF"  # 背景性元素、被弱化的次要系列（此时只留一个彩色系列做高亮）
BLACK = "#000000"
MARKERS = ["o", "s", "^", "D", "v", "P"]
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]
SEQ_CMAP = "viridis"    # 连续量（大小）：单调变亮的色图
DIV_CMAP = "RdBu_r"     # 有正负/有中点的量：发散色图，中点必须对准 0（或基准值）

_RAINBOW = {"jet", "rainbow", "hsv", "gist_rainbow", "nipy_spectral", "gist_ncar",
            "turbo", "spectral", "prism", "flag"}

# ---------------------------------------------------------------------------
# 期刊 / 会议规格（常见值，单位 mm 和 pt；以目标期刊最新作者须知为准）
#   single/mid/double: 单栏 / 1.5 栏 / 双栏（通栏）宽度
#   max_h: 版心高度；family: 正文图字体族；size: 图内基准字号；min_size: 最小字号
#   label: 面板编号样式，"a" -> 粗体小写 a，"A" -> 粗体大写 A，"(a)" -> (a)
# ---------------------------------------------------------------------------
VENUES = {
    "default":  dict(single=89, mid=120, double=183, max_h=247, family="sans", size=7, min_size=5, label="a"),
    "nature":   dict(single=89, mid=120, double=183, max_h=247, family="sans", size=7, min_size=5, label="a"),
    "science":  dict(single=57, mid=121, double=184, max_h=None, family="sans", size=7, min_size=5, label="A"),
    "cell":     dict(single=85, mid=114, double=174, max_h=None, family="sans", size=7, min_size=6, label="A"),
    "pnas":     dict(single=87, mid=114, double=178, max_h=225, family="sans", size=7, min_size=6, label="A"),
    "elsevier": dict(single=90, mid=140, double=190, max_h=None, family="sans", size=8, min_size=7, label="(a)"),
    "springer": dict(single=84, mid=129, double=174, max_h=234, family="sans", size=8, min_size=7, label="(a)"),
    "plos":     dict(single=132, mid=None, double=190.5, max_h=222, family="sans", size=8, min_size=8, label="A"),
    "acs":      dict(single=82.5, mid=None, double=177.8, max_h=None, family="sans", size=7, min_size=4.5, label="(a)"),
    "rsc":      dict(single=83, mid=None, double=171, max_h=None, family="sans", size=7, min_size=5, label="(a)"),
    "aps":      dict(single=86, mid=140, double=178, max_h=None, family="sans", size=8, min_size=6, label="(a)"),
    "ieee":     dict(single=88.9, mid=None, double=181.9, max_h=None, family="serif", size=8, min_size=7, label="(a)"),
    "acm":      dict(single=84.6, mid=None, double=177.8, max_h=None, family="serif", size=8, min_size=6, label="(a)"),
    "neurips":  dict(single=139.7, mid=None, double=139.7, max_h=None, family="serif", size=8, min_size=6, label="(a)"),
    "iclr":     dict(single=139.7, mid=None, double=139.7, max_h=None, family="serif", size=8, min_size=6, label="(a)"),
    "icml":     dict(single=82.5, mid=None, double=171.5, max_h=None, family="serif", size=8, min_size=6, label="(a)"),
    "cvpr":     dict(single=82.5, mid=None, double=174.6, max_h=None, family="serif", size=8, min_size=6, label="(a)"),
    "acl":      dict(single=77, mid=None, double=160, max_h=None, family="serif", size=8, min_size=6, label="(a)"),
    "aaai":     dict(single=83.8, mid=None, double=177.8, max_h=None, family="serif", size=8, min_size=6, label="(a)"),
    "lncs":     dict(single=122, mid=None, double=122, max_h=None, family="serif", size=8, min_size=6, label="(a)"),
    # 中文期刊：宋体 + Times New Roman，六号字（7.5 pt）；半栏约 80 mm，通栏约 165 mm
    "cn":       dict(single=80, mid=None, double=165, max_h=None, family="serif", size=7.5, min_size=6.5, label="(a)", cjk=True),
    # 学位论文：A4 版心宽约 150 mm，小五号字（9 pt）；"single" 即整页宽，并排两图各用 72 mm
    "thesis":   dict(single=150, mid=None, double=150, max_h=220, family="serif", size=9, min_size=7.5, label="(a)", cjk=True),
    # 幻灯片（16:9，338.7 × 190.5 mm）：半页 160 mm / 整页内容区 320 mm，字大、线粗
    "slides":   dict(single=160, mid=240, double=320, max_h=170, family="sans", size=14, min_size=10, label="a",
                     rc={"lines.linewidth": 2.0, "lines.markersize": 6, "axes.linewidth": 1.0,
                         "xtick.major.width": 1.0, "ytick.major.width": 1.0,
                         "xtick.major.size": 4, "ytick.major.size": 4, "patch.linewidth": 1.0}),
}
_ALIASES = {
    "nat": "nature", "nature communications": "nature", "ncomms": "nature", "sci": "science",
    "cell press": "cell", "neuron": "cell", "ieee trans": "ieee", "tpami": "ieee", "nips": "neurips",
    "iccv": "cvpr", "eccv": "lncs", "emnlp": "acl", "naacl": "acl", "prl": "aps", "pre": "aps",
    "jacs": "acs", "中文": "cn", "中文期刊": "cn", "chinese": "cn", "学位论文": "thesis",
    "毕业论文": "thesis", "dissertation": "thesis", "plos one": "plos", "wiley": "default",
    "ppt": "slides", "slide": "slides", "幻灯片": "slides", "答辩": "slides",
}

_LATIN = {
    "sans": ["Arial", "Helvetica", "Helvetica Neue", "Liberation Sans", "Arimo", "Nimbus Sans",
             "TeX Gyre Heros", "DejaVu Sans"],
    "serif": ["Times New Roman", "Times", "Liberation Serif", "Tinos", "Nimbus Roman",
              "TeX Gyre Termes", "STIXGeneral", "DejaVu Serif"],
}
_CJK = {
    "sans": ["Noto Sans CJK SC", "Noto Sans SC", "Source Han Sans SC", "Source Han Sans CN",
             "Microsoft YaHei", "SimHei", "PingFang SC", "Heiti SC", "WenQuanYi Micro Hei",
             "WenQuanYi Zen Hei", "Droid Sans Fallback", "Arial Unicode MS"],
    "serif": ["SimSun", "NSimSun", "Songti SC", "STSong", "Noto Serif CJK SC", "Noto Serif SC",
              "Source Han Serif SC", "Source Han Serif CN", "FangSong", "AR PL UMing CN"],
}

_state = {"venue": "default", "spec": VENUES["default"], "latin": None, "cjk": None,
          "size": 7, "min_size": 5, "fonts_registered": False}


# ---------------------------------------------------------------------------
# 样式
# ---------------------------------------------------------------------------
def _register_extra_fonts(extra_dirs=()):
    """把 skill 的 assets/fonts、/mnt/data、当前目录里的字体文件注册给 matplotlib。
    用户上传的 .ttf/.otf/.ttc（例如 SimSun、思源黑体）这样就能直接用。"""
    here = os.path.dirname(os.path.abspath(__file__))
    dirs = [os.path.join(here, "..", "assets", "fonts"), os.path.join(here, "fonts"),
            "/mnt/data", os.getcwd(), *extra_dirs]
    added = []
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for ext in ("ttf", "otf", "ttc", "TTF", "OTF", "TTC"):
            for path in glob.glob(os.path.join(d, "*." + ext)):
                try:
                    fm.fontManager.addfont(path)
                    added.append(os.path.basename(path))
                except Exception:
                    pass
    return added


def _first_available(candidates):
    names = {f.name for f in fm.fontManager.ttflist}
    for c in candidates:
        if c in names:
            return c
    return None


def _resolve_venue(venue):
    key = str(venue or "default").strip().lower()
    key = _ALIASES.get(key, key)
    if key not in VENUES:
        for k in VENUES:
            if k != "default" and k in key:
                return k, VENUES[k]
        warnings.warn("pubfig: 不认识的期刊 %r，使用 default（89/183 mm，无衬线 7 pt）。"
                      "可用: %s" % (venue, ", ".join(sorted(VENUES))))
        key = "default"
    return key, VENUES[key]


def setup(venue="default", family=None, size=None, min_size=None, font=None,
          cjk_font=None, cjk_first=False, font_dirs=(), rc=None, quiet=False):
    """应用论文图样式。

    venue   : VENUES 里的键（nature/science/cell/ieee/neurips/cn/thesis ...）
    family  : "sans" 或 "serif"，默认跟随期刊
    size    : 图内基准字号（pt），默认跟随期刊
    font    : 指定西文字体名（否则按候选表找：Arial -> Liberation Sans -> DejaVu Sans）
    cjk_font: 指定中文字体名（否则自动找；找不到时中文会缺字，check() 会报）
    cjk_first: True 时把中文字体排在最前（西文和数字也用中文字体里的字形）。
              只在 matplotlib < 3.6（不支持按字形回退）时才需要。
    返回 dict：实际解析到的字体、字号——如果用了替代字体，要如实告诉用户。
    """
    key, spec = _resolve_venue(venue)
    family = family or spec["family"]
    size = float(size or spec["size"])
    min_size = float(min_size or spec["min_size"])
    added = _register_extra_fonts(font_dirs)

    latin = font if font and _first_available([font]) else _first_available(_LATIN[family])
    wanted_latin = font or _LATIN[family][0]
    cjk = cjk_font if cjk_font and _first_available([cjk_font]) else (
        _first_available(_CJK[family]) or _first_available(_CJK["sans"] + _CJK["serif"]))

    # matplotlib >= 3.6 支持按字形回退：西文字体在前，中文字体在后，
    # 于是"中文宋体 + 英文 Times New Roman"自然成立。
    fallback_ok = tuple(int(x) for x in mpl.__version__.split(".")[:2]) >= (3, 6)
    families = [f for f in (latin, cjk) if f]
    if cjk and (cjk_first or (not fallback_ok and spec.get("cjk"))):
        families = [cjk, latin]
    if not families:
        families = ["DejaVu Sans"]

    small = max(size - 1, min_size)
    params = {
        # 字体
        "font.family": families,
        "font.size": size,
        "axes.labelsize": size,
        "axes.titlesize": size,
        "axes.titleweight": "normal",
        "axes.titlelocation": "left",
        "xtick.labelsize": small,
        "ytick.labelsize": small,
        "legend.fontsize": small,
        "legend.title_fontsize": small,
        "figure.titlesize": size,
        "mathtext.fontset": "stix" if family == "serif" else "dejavusans",
        "axes.unicode_minus": families[0] != cjk,
        "text.usetex": False,
        # 坐标轴与刻度
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelpad": 2.5,
        "axes.titlepad": 4,
        "axes.axisbelow": True,
        "axes.grid": False,
        "axes.prop_cycle": cycler(color=COLORS),
        "axes.formatter.use_mathtext": True,
        "axes.formatter.limits": (-3, 4),
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.major.pad": 2, "ytick.major.pad": 2,
        "grid.linewidth": 0.4, "grid.color": "#D9D9D9",
        # 图元
        "lines.linewidth": 1.0,
        "lines.markersize": 3.5,
        "lines.markeredgewidth": 0.6,
        "patch.linewidth": 0.6,
        "hatch.linewidth": 0.5,
        "errorbar.capsize": 1.5,
        "scatter.edgecolors": "none",
        "boxplot.flierprops.markersize": 2,
        "boxplot.boxprops.linewidth": 0.6,
        "boxplot.whiskerprops.linewidth": 0.6,
        "boxplot.capprops.linewidth": 0.6,
        "boxplot.medianprops.linewidth": 0.9,
        "boxplot.medianprops.color": "black",
        "image.cmap": SEQ_CMAP,
        # 图例
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "legend.handletextpad": 0.5,
        "legend.labelspacing": 0.3,
        "legend.columnspacing": 1.0,
        "legend.borderaxespad": 0.3,
        "legend.borderpad": 0.2,
        # 版面与导出：不用 bbox_inches="tight"，否则物理尺寸会变
        "figure.dpi": 150,
        "figure.facecolor": "white",
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.w_pad": 0.03,
        "figure.constrained_layout.h_pad": 0.03,
        "figure.constrained_layout.wspace": 0.03,
        "figure.constrained_layout.hspace": 0.03,
        "savefig.dpi": 600,
        "savefig.bbox": "standard",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,   # 嵌入 TrueType，文字可编辑；Type 3 会被 IEEE 等拒收
        "ps.fonttype": 42,
        "svg.fonttype": "none",  # SVG 里文字保持为文字，方便在 Illustrator/Inkscape 里改
    }
    if family == "sans" and latin and latin != "DejaVu Sans":
        params.update({"mathtext.fontset": "custom", "mathtext.rm": latin,
                       "mathtext.it": latin + ":italic", "mathtext.bf": latin + ":bold",
                       "mathtext.sf": latin, "mathtext.fallback": "cm"})
    if "figure.labelsize" in mpl.rcParams:   # fig.supxlabel / supylabel 的字号（matplotlib >= 3.6）
        params["figure.labelsize"] = size
    params.update(spec.get("rc", {}))
    if rc:
        params.update(rc)
    mpl.rcParams.update(params)

    _state.update(venue=key, spec=spec, latin=latin, cjk=cjk, size=size, min_size=min_size,
                  family=family, wanted_latin=wanted_latin, fonts_registered=True)
    out = info()
    out["fonts_added"] = added
    if not quiet:
        msg = "pubfig: %s | 单栏 %g mm / 双栏 %g mm | 字号 %g pt | 西文 %s | 中文 %s" % (
            key, spec["single"], spec["double"], size, latin, cjk or "无（中文会缺字）")
        if latin != wanted_latin:
            msg += "\n  注意: 环境里没有 %s，用了替代字体 %s（PDF/SVG 里文字仍可编辑，可事后替换）。" % (
                wanted_latin, latin)
        _say(msg)
    return out


def fontsize(delta=0):
    """基准字号 + delta（pt），但不低于当前期刊的最小字号。
    柱顶数值、格内数字等次要文字用 pf.fontsize(-1)，不要手写 fontsize=5。"""
    return max(_state["size"] + delta, _state["min_size"])


def info():
    """当前样式信息：期刊、栏宽、字号、实际字体。"""
    s = _state
    return dict(venue=s["venue"], single_mm=s["spec"]["single"], mid_mm=s["spec"].get("mid"),
                double_mm=s["spec"]["double"], max_height_mm=s["spec"].get("max_h"),
                font_size=s["size"], min_font_size=s["min_size"], latin_font=s["latin"],
                cjk_font=s["cjk"], panel_label_style=s["spec"]["label"])


# ---------------------------------------------------------------------------
# 建图
# ---------------------------------------------------------------------------
def width_mm(width="single"):
    """"single" / "mid" / "double" 或数字（mm）-> 宽度（mm）。"""
    if isinstance(width, str):
        w = _state["spec"].get(width)
        if w is None:
            raise ValueError("期刊 %s 没有定义 %r 栏宽；请直接给毫米数。" % (_state["venue"], width))
        return float(w)
    return float(width)


def figure(width="single", height=None, aspect=0.75, nrows=1, ncols=1, **kwargs):
    """按期刊栏宽建图，返回 (fig, axes)。

    width : "single" / "mid" / "double" 或毫米数
    height: 毫米数；不给则按每个面板 高/宽 = aspect 推算
    其余参数传给 plt.subplots（sharex、sharey、gridspec_kw ...）。
    """
    w = width_mm(width)
    h = float(height) if height is not None else w / ncols * aspect * nrows
    return plt.subplots(nrows, ncols, figsize=(w * MM, h * MM), **kwargs)


def mosaic(layout, width="double", height=None, aspect=0.5, **kwargs):
    """不规则多面板。layout 用 subplot_mosaic 的写法，例如 "AAB;CDB"。
    返回 (fig, {名字: ax})。"""
    w = width_mm(width)
    h = float(height) if height is not None else w * aspect
    return plt.subplot_mosaic(layout, figsize=(w * MM, h * MM), **kwargs)


# ---------------------------------------------------------------------------
# 标注
# ---------------------------------------------------------------------------
def _flat_axes(axes):
    if isinstance(axes, dict):
        return [axes[k] for k in sorted(axes)]
    if isinstance(axes, mpl.axes.Axes):
        return [axes]
    return [a for a in np.asarray(axes, dtype=object).ravel() if a is not None]


def panel_labels(axes, labels=None, style=None, size=None, dy=3.0, align=True):
    """给每个面板加编号（a, b, c ...），放在面板左上角、对齐到 y 轴刻度标签的左缘。

    axes  : Axes 列表 / 数组 / mosaic 返回的 dict（按键名排序）
    labels: 自定义文字；默认按 style 生成
    style : "a" 粗体小写、"A" 粗体大写、"(a)" 括号小写；默认跟随期刊
    align : True 时同一列的编号左对齐、同一行的编号顶端对齐
    """
    axs = _flat_axes(axes)
    if not axs:
        return []
    style = style or _state["spec"]["label"]
    if labels is None:
        base = "abcdefghijklmnopqrstuvwxyz"
        labels = [{"a": base[i], "A": base[i].upper(), "(a)": "(%s)" % base[i],
                   "(A)": "(%s)" % base[i].upper()}.get(style, base[i]) for i in range(len(axs))]
    size = size or _state["size"] + 1
    fig = axs[0].figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px2pt = 72.0 / fig.dpi
    offsets, keys, col_keys = [], [], []
    for ax in axs:
        tight = ax.get_tightbbox(renderer)
        box = ax.get_window_extent(renderer)
        offsets.append(max(0.0, (box.x0 - tight.x0) * px2pt) if tight is not None else 0.0)
        ss = ax.get_subplotspec() if hasattr(ax, "get_subplotspec") else None
        keys.append((id(ss.get_gridspec()), ss.rowspan.start) if ss is not None else id(ax))
        col_keys.append((id(ss.get_gridspec()), ss.colspan.start) if ss is not None else id(ax))
    for i, (ax, lab) in enumerate(zip(axs, labels)):
        # 面板有左对齐小标题而左侧没有刻度标签（如图片面板）时，编号会和标题叠在一起：
        # 把编号挪进左边距，排版引擎会自动让出位置。
        if ax._left_title.get_text().strip():
            offsets[i] = max(offsets[i], size * 0.72 * len(lab) + 2.5)
    if align:   # 同一列的面板共用左偏移，编号才上下对齐；不同列互不影响，
        col_off = {}   # 否则一个面板的长刻度标签会让所有面板都留出同样宽的左边距
        for ck, off in zip(col_keys, offsets):
            col_off[ck] = max(col_off.get(ck, 0.0), off)
        offsets = [col_off[ck] for ck in col_keys]
    weight = "normal" if style.startswith("(") else "bold"
    out = [ax.annotate(lab, xy=(0, 1), xycoords="axes fraction", xytext=(-off, dy),
                       textcoords="offset points", ha="left", va="bottom",
                       fontsize=size, fontweight=weight, annotation_clip=False)
           for ax, lab, off in zip(axs, labels, offsets)]
    if align:
        # 同一行里较矮的面板（如等比例热图）把编号抬到行顶。
        # 编号的位置会反过来影响排版，所以迭代几次到稳定。
        for _ in range(6):
            fig.canvas.draw()
            tops = [ax.get_window_extent(renderer).y1 for ax in axs]
            row_top = {}
            for key, top in zip(keys, tops):
                row_top[key] = max(row_top.get(key, -np.inf), top)
            changed = False
            for ann, key, top, off in zip(out, keys, tops, offsets):
                rise = (row_top[key] - top) * px2pt
                if abs(dy + rise - ann.xyann[1]) > 0.2:
                    ann.xyann = (-off, dy + rise)
                    changed = True
            if not changed:
                break
    return out


def label_lines(ax, labels=None, pad=3.0, colored=True, fontsize=None, min_gap=None):
    """在每条线的右端直接写名字，代替图例（读者不用来回对照）。
    自动上下错开避免重叠。labels 可给 {线的 label: 显示文字}。
    colored=True 时文字用加深后的线条颜色（线尾挤在一起时靠颜色对应）；False 用黑色。"""
    fig = ax.figure
    fontsize = fontsize or mpl.rcParams["legend.fontsize"]
    if not isinstance(fontsize, (int, float)):
        fontsize = _state["size"] - 1
    min_gap = min_gap or fontsize * 1.15
    items = []
    for ln in ax.get_lines():
        name = ln.get_label()
        if not name or str(name).startswith("_"):
            continue
        x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
        ok = np.isfinite(x) & np.isfinite(y)
        if not ok.any():
            continue
        i = np.where(ok)[0][np.argmax(x[ok])]
        text = labels.get(name, name) if isinstance(labels, dict) else name
        items.append([ln, x[i], y[i], text])
    if not items:
        return []
    fig.canvas.draw()
    px2pt = 72.0 / fig.dpi
    ypt = [ax.transData.transform((it[1], it[2]))[1] * px2pt for it in items]
    order = np.argsort(ypt)
    placed = [ypt[j] for j in order]
    for _ in range(50):  # 简单的松弛：相邻标签至少隔 min_gap
        moved = False
        for k in range(1, len(placed)):
            gap = placed[k] - placed[k - 1]
            if gap < min_gap:
                shift = (min_gap - gap) / 2
                placed[k - 1] -= shift
                placed[k] += shift
                moved = True
        if not moved:
            break
    out = []
    for rank, j in enumerate(order):
        ln, x, y, text = items[j]
        dy = placed[rank] - ypt[j]
        out.append(ax.annotate(text, xy=(x, y), xytext=(pad, dy), textcoords="offset points",
                               ha="left", va="center", fontsize=fontsize,
                               color=shade(ln.get_color(), 0.25) if colored else "black",
                               annotation_clip=False))
    return out


def significance(ax, x1, x2, y, text="*", h=None, lw=0.6, fontsize=None, color="black"):
    """在 x1 和 x2 之间、高度 y 处画显著性括号并写 text（"*"、"n.s."、"p = 0.003"）。
    caption 里必须写明检验方法和 * 对应的阈值。"""
    y0, y1 = ax.get_ylim()
    h = (y1 - y0) * 0.02 if h is None else h
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=lw, color=color, clip_on=False,
            solid_capstyle="butt", label="_nolegend_")
    return ax.text((x1 + x2) / 2, y + h, text, ha="center", va="bottom", color=color,
                   fontsize=fontsize or _state["size"] - 1)


def tint(color, f=0.6):
    """把颜色与白色混合，f=0 原色，f=1 纯白。用于柱子填充、置信带。"""
    r, g, b = to_rgb(color)
    return to_hex((r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f))


def shade(color, f=0.25):
    """把颜色与黑色混合，f=0 原色，f=1 纯黑。用于彩色文字（浅色直接当文字色对比度不够）。"""
    r, g, b = to_rgb(color)
    return to_hex((r * (1 - f), g * (1 - f), b * (1 - f)))


_CJK_RE = re.compile(u"[\u2e80-\u9fff\uf900-\ufaff]")
_ASCII_RUN = re.compile(r"[\x21-\x7e](?:[\x20-\x7e]*[\x21-\x7e])?")
_MATH_ESC = {" ": r"\ ", "%": r"\%", "#": r"\#", "_": r"\_", "&": r"\&", "{": r"\{", "}": r"\}"}


def _wrap_latin(s):
    """"时间 $t$ / min" -> "时间 $t$ $\\mathrm{/\\ min}$"：公式外的西文也交给数学字体排。"""
    out = []
    for i, part in enumerate(re.split(r"(\$[^$]*\$)", s)):
        if i % 2 == 1:
            out.append(part)
            continue
        pos = 0
        for m in _ASCII_RUN.finditer(part):
            run = m.group(0)
            out.append(part[pos:m.start()])
            pos = m.end()
            if any(ch in run for ch in "\\^~") or not any(ch.isalnum() for ch in run):
                out.append(run)
            else:
                out.append("$\\mathrm{%s}$" % "".join(_MATH_ESC.get(ch, ch) for ch in run))
        out.append(part[pos:])
    return "".join(out)


def fix_cjk_math(fig):
    """修复"中文 + $公式$"写在同一段文字里时中文变方框的问题，返回处理的段数。

    matplotlib 只要字符串里有 $...$ 就整段交给公式引擎，而公式引擎不做字体回退，
    于是排在西文字体后面的中文字体用不上。这里把这类文字改成以中文字体为主字体，
    并把公式外的西文包进 \\mathrm{}（由数学字体排，serif 下是 Times 风格的 STIX）。
    check() 和 save() 会自动调用；可重复调用。刻度标签不处理（它们由 formatter 生成）。"""
    cjk, latin = _state.get("cjk"), _state.get("latin")
    if not cjk:
        return 0
    n = 0
    for t in fig.findobj(mpl.text.Text):
        s = t.get_text()
        if "$" in s and _CJK_RE.search(s):
            new = _wrap_latin(s)
            if new != s:
                t.set_text(new)
            fam = t.get_fontfamily()
            if not fam or fam[0] != cjk:
                t.set_fontfamily([f for f in (cjk, latin) if f])
                n += 1
    return n


def placeholder_mark(fig, text="PLACEHOLDER DATA"):
    """用户还没给真实数据、图里是示意数据时，必须打这个水印，避免被误当成结果。"""
    t = fig.text(0.5, 0.5, text, ha="center", va="center", rotation=25, color="#C00000",
                 alpha=0.28, fontsize=max(_state["size"] * 2.2, 14), fontweight="bold",
                 zorder=1000, gid="pubfig-placeholder")
    t.set_in_layout(False)
    return t


# ---------------------------------------------------------------------------
# 自检
# ---------------------------------------------------------------------------
_MACHADO = {
    "protan": np.array([[0.152286, 1.052583, -0.204868],
                        [0.114503, 0.786281, 0.099216],
                        [-0.003882, -0.048116, 1.051998]]),
    "deutan": np.array([[0.367322, 0.860646, -0.227968],
                        [0.280085, 0.672501, 0.047413],
                        [-0.011820, 0.042940, 0.968881]]),
}


def _lin(c):
    c = np.asarray(to_rgb(c), float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _oklab(lin):
    r, g, b = np.clip(lin, 0, 1)
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l, m, s = np.cbrt([l, m, s])
    return np.array([0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
                     1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
                     0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s])


def color_distance(c1, c2, vision=None):
    """两个颜色的 OKLab 色差 ×100。vision: None（正常）/ "protan" / "deutan"。"""
    a, b = _lin(c1), _lin(c2)
    if vision:
        a, b = _MACHADO[vision] @ a, _MACHADO[vision] @ b
    return float(np.linalg.norm(_oklab(a) - _oklab(b)) * 100)


class _LogGrab(logging.Handler):
    def __init__(self):
        logging.Handler.__init__(self)
        self.messages = []

    def emit(self, record):
        try:
            self.messages.append(record.getMessage())
        except Exception:
            pass


def _short(s, n=24):
    s = " ".join(str(s).replace("\\mathdefault", "").replace("$", "").replace("{", "")
                 .replace("}", "").split())
    return s if len(s) <= n else s[: n - 1] + "…"


def _visible_texts(fig):
    """收集真正会被画出来的文字：(类别, Text)。"""
    out = []
    for t in fig.texts:
        out.append(("figure", t))
    for leg in fig.legends:
        out += [("legend", t) for t in leg.get_texts()] + [("legend", leg.get_title())]
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        out += [("text", t) for t in ax.texts]
        out += [("title", t) for t in (ax.title, ax._left_title, ax._right_title)]
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            out += [("legend", t) for t in leg.get_texts()] + [("legend", leg.get_title())]
        if not ax.axison:
            continue
        for axis in (ax.xaxis, ax.yaxis):
            if not axis.get_visible():
                continue
            out.append(("axis label", axis.label))
            out.append(("tick", axis.get_offset_text()))
            lo, hi = sorted(axis.get_view_interval())
            tol = (hi - lo) * 1e-6 + 1e-12
            for tick in list(axis.get_major_ticks()) + list(axis.get_minor_ticks()):
                try:
                    loc = tick.get_loc()
                except Exception:
                    continue
                if lo - tol <= loc <= hi + tol:
                    out += [("tick", tick.label1), ("tick", tick.label2)]
    seen, res = set(), []
    for kind, t in out:
        if t is None or id(t) in seen:
            continue
        seen.add(id(t))
        if t.get_visible() and t.get_text().strip() and t.get_gid() != "pubfig-placeholder":
            res.append((kind, t))
    return res


def _series_styles(ax):
    """这个坐标系里各数据系列的 (颜色, 冗余编码) 列表。冗余编码 = 线型+标记 / 填充纹理。"""
    out = []

    def add_line(ln):
        has_line = ln.get_linestyle() not in ("None", "", " ", None) and ln.get_linewidth() > 0
        has_marker = ln.get_marker() not in ("None", "", " ", None)
        if not ln.get_visible() or not (has_line or has_marker):
            return
        col = ln.get_color() if has_line else ln.get_markerfacecolor()
        try:
            out.append((to_hex(col), ("line", str(ln.get_linestyle()) if has_line else "",
                                      str(ln.get_marker()) if has_marker else "")))
        except Exception:
            pass

    for ln in ax.get_lines():
        if not str(ln.get_label()).startswith("_"):
            add_line(ln)
    for cont in ax.containers:
        if str(cont.get_label()).startswith("_"):
            continue
        patches = getattr(cont, "patches", None)
        if patches:
            try:
                out.append((to_hex(patches[0].get_facecolor()), ("bar", str(patches[0].get_hatch()))))
            except Exception:
                pass
        elif getattr(cont, "lines", None) and cont.lines[0] is not None:
            add_line(cont.lines[0])
    for coll in ax.collections:
        if isinstance(coll, mpl.collections.PathCollection) and coll.get_array() is None:
            fc = coll.get_facecolor()
            if len(fc) == 1 and not str(coll.get_label()).startswith("_"):
                shape = hash(coll.get_paths()[0].vertices.tobytes()) if len(coll.get_paths()) else 0
                out.append((to_hex(fc[0]), ("scatter", shape)))
    return out


def check(fig, venue=None, min_size=None, quiet=False):
    """交付前自检。返回问题列表（字符串，带 [错误]/[警告]/[提示] 前缀）并打印。

    [错误] 必须修：文字被裁掉、文字互相重叠、缺字形、超出版心。
    [警告] 一般要修：字太小、线太细、彩虹色图、颜色在色弱下分不清。
    [提示] 看情况：非标准栏宽、图内标题、缺轴标签、图例压数据、双 y 轴。
    """
    spec = _resolve_venue(venue)[1] if venue else _state["spec"]
    min_size = float(min_size or (spec["min_size"] if venue else _state["min_size"]))
    issues = []

    # 1) 渲染一次，顺便抓缺字警告
    fixed = fix_cjk_math(fig)
    grab = _LogGrab()   # 公式引擎缺字只写日志、不发 warning，两边都要接
    logging.getLogger("matplotlib").addHandler(grab)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig.canvas.draw()
    finally:
        logging.getLogger("matplotlib").removeHandler(grab)
    missing = sorted({m for m in [str(w.message) for w in caught] + grab.messages
                      if "missing from" in m.lower() or "does not have a glyph" in m.lower()})
    if not missing and not _state.get("cjk"):
        han = [t.get_text() for t in fig.findobj(mpl.text.Text)
               if t.get_visible() and _CJK_RE.search(t.get_text())]
        if han:
            missing = ["图里有中文（如“%s”）但环境里没有中文字体" % _short(han[0], 12)] * len(han)
    if missing:
        issues.append("[错误] 有字符缺字形，会显示成方框（%d 处，例: %s）。中文需要中文字体："
                      "让用户上传 .ttf/.otf 后重新 pf.setup()，或改用英文标注。" % (len(missing), _short(missing[0], 60)))
    renderer = fig.canvas.get_renderer()

    # 2) 尺寸
    w_mm, h_mm = fig.get_figwidth() * 25.4, fig.get_figheight() * 25.4
    widths = [v for v in (spec["single"], spec.get("mid"), spec["double"]) if v]
    if w_mm > max(widths) + 1.0:
        issues.append("[错误] 图宽 %.1f mm 超过版心最大宽度 %g mm。" % (w_mm, max(widths)))
    elif min(abs(w_mm - v) for v in widths) > 1.5:
        issues.append("[提示] 图宽 %.1f mm 不是标准栏宽（%s mm）；确认是有意为之。" % (
            w_mm, " / ".join("%g" % v for v in widths)))
    if spec.get("max_h") and h_mm > spec["max_h"] + 1.0:
        issues.append("[错误] 图高 %.1f mm 超过版心高度 %g mm（还要给 caption 留位置）。" % (h_mm, spec["max_h"]))

    # 3) 文字：字号、裁切、重叠
    texts = _visible_texts(fig)
    W, H = fig.bbox.width, fig.bbox.height
    boxes, small, clipped = [], [], []
    for kind, t in texts:
        try:
            bb = t.get_window_extent(renderer)
        except Exception:
            continue
        if bb.width <= 0 or bb.height <= 0:
            continue
        fs = t.get_fontsize()
        if fs < min_size - 0.05:
            small.append("%s(%.1f pt)" % (_short(t.get_text(), 14), fs))
        if bb.x0 < -1.5 or bb.y0 < -1.5 or bb.x1 > W + 1.5 or bb.y1 > H + 1.5:
            clipped.append(_short(t.get_text()))
        boxes.append((kind, t, bb))
    if small:
        issues.append("[警告] %d 处文字小于 %g pt（印刷后难读）: %s" % (
            len(small), min_size, "、".join(small[:5]) + (" …" if len(small) > 5 else "")))
    if clipped:
        issues.append("[错误] %d 处文字超出画布被裁掉: %s。加大图高/图宽、缩短文字，"
                      "或确认用了 constrained layout。" % (len(clipped), "、".join(clipped[:5])))
    overlaps, tick_overlaps = [], []
    if len(boxes) <= 800:
        pad = 0.5
        for (k1, t1, b1), (k2, t2, b2) in combinations(boxes, 2):
            if t1.get_rotation() % 90 or t2.get_rotation() % 90:
                continue  # 斜排文字的外接框不可靠，靠肉眼看
            ox = min(b1.x1, b2.x1) - max(b1.x0, b2.x0) - pad
            oy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0) - pad
            if ox > 0 and oy > 0 and ox * oy > 0.05 * min(b1.width * b1.height, b2.width * b2.height):
                pair = "“%s”×“%s”" % (_short(t1.get_text(), 14), _short(t2.get_text(), 14))
                (tick_overlaps if k1 == k2 == "tick" else overlaps).append(pair)
    if tick_overlaps:
        issues.append("[错误] 刻度标签互相重叠 %d 对（例: %s）。减少刻度数量、换单位/科学计数缩短数字、"
                      "旋转类别标签，或加大图尺寸。" % (len(tick_overlaps), tick_overlaps[0]))
    if overlaps:
        issues.append("[错误] %d 对文字互相重叠: %s。挪开标注/图例、缩短文字、加大面板间距或图尺寸。" % (
            len(overlaps), "、".join(overlaps[:4]) + (" …" if len(overlaps) > 4 else "")))

    # 4) 逐坐标系检查
    data_axes = [ax for ax in fig.axes if ax.get_visible() and ax.axison and ax.has_data()]
    sup = {"x": bool(getattr(fig, "_supxlabel", None) is not None and fig._supxlabel.get_text().strip()),
           "y": bool(getattr(fig, "_supylabel", None) is not None and fig._supylabel.get_text().strip())}
    panels = [ax for ax in data_axes if ax.get_label() != "<colorbar>"]
    for ax in data_axes:
        if ax.get_label() == "<colorbar>":
            tag = "色条"
        else:
            tag = "面板 %d " % (panels.index(ax) + 1) if len(panels) > 1 else "图"
            if getattr(ax, "get_subplotspec", lambda: None)() is not None:
                bb = ax.get_window_extent(renderer)
                aw, ah = bb.width / fig.dpi * 25.4, bb.height / fig.dpi * 25.4
                if aw < 12 or ah < 10:
                    issues.append("[警告] %s的绘图区只有 %.0f × %.0f mm，被挤得太小：通常是长的刻度标签、"
                                  "图例或标注占掉了空间。给长标签换行、共享坐标轴去掉重复的刻度标签、"
                                  "减少面板数，或加大图幅。" % (tag, aw, ah))
        for axis, name in ((ax.xaxis, "x"), (ax.yaxis, "y")):
            shown = [t for t in axis.get_ticklabels() if t.get_visible() and t.get_text().strip()]
            categorical = type(getattr(axis, "units", None)).__name__ == "UnitData" or any(
                not _is_number(t.get_text()) for t in shown)
            if shown and not axis.label.get_text().strip() and not categorical and not sup[name]:
                issues.append("[提示] %s缺 %s 轴标签（要写物理量和单位；几个面板共用一个标签时用 "
                              "fig.sup%slabel）。" % (tag, name, name))
        thin = [ln for ln in ax.get_lines() if ln.get_visible()
                and ln.get_linestyle() not in ("None", "", " ") and 0 < ln.get_linewidth() < 0.25]
        if thin:
            issues.append("[警告] %s有 %d 条线细于 0.25 pt，印刷时可能断线或消失。" % (tag, len(thin)))
        for art in list(ax.images) + list(ax.collections):
            cm = getattr(art, "get_cmap", lambda: None)()
            has_arr = getattr(art, "get_array", lambda: None)() is not None
            if cm is not None and has_arr and cm.name.lower().replace("_r", "") in _RAINBOW:
                issues.append("[警告] %s用了彩虹色图 %s：亮度不单调，会制造假边界，色弱和灰度下不可读。"
                              "连续量用 viridis/cividis，有正负用 RdBu_r 并把中点对准 0。" % (tag, cm.name))
                break
        # 颜色可分性
        styles = _series_styles(ax)
        uniq = {}
        for col, enc in styles:
            uniq.setdefault(col, set()).add(enc)
        cols = list(uniq)
        if len(cols) > 7:
            issues.append("[提示] %s有 %d 种类别颜色，超过 6–7 种后很难分辨：合并次要类别、"
                          "拆成小面板，或只高亮关键系列、其余用灰色。" % (tag, len(cols)))
        bad = []
        for c1, c2 in combinations(cols, 2):
            redundant = uniq[c1].isdisjoint(uniq[c2])  # 线型/标记/纹理也不同
            normal = color_distance(c1, c2)
            cvd = min(color_distance(c1, c2, "protan"), color_distance(c1, c2, "deutan"))
            if normal < 15:
                bad.append("%s/%s 本身就太接近" % (c1, c2))
            elif cvd < 6 or (cvd < 8 and not redundant):
                bad.append("%s/%s 红绿色弱下难分(ΔE %.1f)" % (c1, c2, cvd))
        if bad:
            issues.append("[警告] %s颜色可分性不足: %s。换用 pf.COLORS，或同时用不同标记/线型/填充纹理。" % (
                tag, "；".join(bad[:3]) + (" …" if len(bad) > 3 else "")))
        # 图例是否压住数据
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            try:
                lb = leg.get_window_extent(renderer)
                hit = False
                for ln in ax.get_lines():
                    xy = np.column_stack([np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)])
                    xy = xy[np.isfinite(xy).all(axis=1)]
                    if len(xy) and ln.get_transform() == ax.transData:
                        p = ax.transData.transform(xy)
                        if ((p[:, 0] > lb.x0) & (p[:, 0] < lb.x1) & (p[:, 1] > lb.y0) & (p[:, 1] < lb.y1)).any():
                            hit = True
                            break
                if not hit:
                    for p in ax.patches:
                        pb = p.get_window_extent(renderer)
                        if pb.width > 0 and pb.height > 0 and pb.overlaps(lb):
                            hit = True
                            break
                if hit:
                    issues.append("[提示] %s的图例压住了数据：挪到空白处、放到坐标系外，或改用 pf.label_lines() 直接标注。" % tag)
            except Exception:
                pass
        if len(panels) == 1 and tag == "图" and ax.get_title().strip():
            issues.append("[提示] 图内有标题“%s”：论文里标题和结论写在 caption，图内一般不放。" % _short(ax.get_title()))
    if getattr(fig, "_suptitle", None) is not None and fig._suptitle.get_text().strip():
        issues.append("[提示] 有整图标题（suptitle）：论文图的标题属于 caption，建议去掉。")
    # 双 y 轴
    seen_pos = {}
    for ax in data_axes:
        key = tuple(np.round(ax.get_position().bounds, 4))
        seen_pos.setdefault(key, []).append(ax)
    if any(len(v) > 1 for v in seen_pos.values()):
        issues.append("[提示] 有双 y 轴：两条线的相对高低和交点完全取决于两个刻度怎么选，容易误导。"
                      "优先拆成上下两个共享 x 轴的面板。")
    if any(t.get_gid() == "pubfig-placeholder" for t in fig.texts):
        issues.append("[提示] 这张图用的是占位数据（带水印）。交付时必须明确告诉用户，拿到真实数据后重画。")

    if not quiet:
        if fixed:
            _say("pubfig.check: 已自动处理 %d 段“中文 + 公式”混排文字（改用中文主字体，避免缺字）。" % fixed)
        head = "pubfig.check: %.1f × %.1f mm，%d 段文字" % (w_mm, h_mm, len(boxes))
        if issues:
            _say(head + "，发现 %d 个问题：" % len(issues))
            for s in issues:
                _say("  " + s)
        else:
            _say(head + "，未发现问题。仍需按最终尺寸看一眼成图。")
    return issues


def _is_number(s):
    s = s.replace("−", "-").replace("$", "").replace("\\mathdefault", "").replace("{", "") \
         .replace("}", "").replace("\\times", "e").replace("^", "").replace("%", "").replace(",", "").strip()
    try:
        float(s)
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# 导出
# ---------------------------------------------------------------------------
def save(fig, stem, formats=("pdf", "svg", "png"), dpi=600, outdir=None, quiet=False):
    """导出论文用文件，返回 {格式: 路径}。

    默认 PDF（矢量，投稿首选）+ SVG（可编辑）+ PNG（600 dpi，预览/Word 用）。
    期刊要求 TIFF/EPS 时加上 "tiff" / "eps"。不裁边，文件的物理尺寸就是建图时的栏宽。
    """
    if outdir is None:
        outdir = "/mnt/data" if os.path.isdir("/mnt/data") else os.getcwd()
    os.makedirs(outdir, exist_ok=True)
    fix_cjk_math(fig)
    paths, notes = {}, []
    ft_log = logging.getLogger("fontTools")   # 嵌入字体时子集化工具会往 stderr 写
    ft_level = ft_log.level                   # "XXXX NOT subset; ... dropped"，无害但吓人
    ft_log.setLevel(logging.ERROR)
    try:
        _export(fig, stem, formats, dpi, outdir, paths, notes)
    finally:
        ft_log.setLevel(ft_level)
    if not quiet:
        _report_saved(fig, paths, notes, dpi)
    return paths


def _export(fig, stem, formats, dpi, outdir, paths, notes):
    for fmt in formats:
        fmt = fmt.lower().lstrip(".")
        fmt = {"tif": "tiff", "jpeg": "jpg"}.get(fmt, fmt)
        path = os.path.join(outdir, "%s.%s" % (stem, fmt))
        kw = {"dpi": dpi} if fmt in ("png", "tiff", "jpg") else {}
        if fmt == "tiff":
            kw["pil_kwargs"] = {"compression": "tiff_lzw"}
        try:
            fig.savefig(path, **kw)
        except Exception as exc:  # 个别 CFF 字体无法以 Type 42 嵌入
            if fmt in ("pdf", "eps"):
                with mpl.rc_context({"pdf.fonttype": 3, "ps.fonttype": 3}):
                    fig.savefig(path, **kw)
                notes.append("%s 以 Type 42 嵌入字体失败（%s），已退回 Type 3；IEEE 等可能拒收，"
                             "换一个 TrueType 字体更稳妥。" % (fmt.upper(), type(exc).__name__))
            else:
                raise
        paths[fmt] = path
        if fmt == "pdf":
            try:
                with open(path, "rb") as fh:
                    if b"/Type3" in fh.read():
                        notes.append("PDF 里含 Type 3 字体（常由数学符号或特殊字体引起）；"
                                     "若期刊要求全部为 TrueType/Type 1，需要换字体或把该文字转曲。")
            except Exception:
                pass


def _report_saved(fig, paths, notes, dpi):
    w, h = fig.get_figwidth() * 25.4, fig.get_figheight() * 25.4
    _say("pubfig.save: %.1f × %.1f mm" % (w, h))
    for fmt, p in paths.items():
        extra = ""
        if fmt in ("png", "tiff", "jpg"):
            try:
                from PIL import Image
                with Image.open(p) as im:
                    px = im.size
            except Exception:
                px = (int(w / 25.4 * dpi), int(h / 25.4 * dpi))
            extra = "  %d × %d px @ %d dpi" % (px[0], px[1], dpi)
        _say("  %-4s %s  (%.0f KB)%s" % (fmt, p, os.path.getsize(p) / 1024, extra))
    for n in notes:
        _say("  注意: " + n)
