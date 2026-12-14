"""Analytic device-bias derivatives of the projected two-mode Hamiltonian.

The coefficients carry derivatives in the physical bias and in a virtual
geometry direction used for the moving-basis connection. All lengths are in
micrometres. The Torch graph only tracks how the explicit formulas depend on
the input geometry, so the resulting loss can train the PINN.
"""
from dataclasses import dataclass
import math

import analytic_geometry as slab
import torch


METHOD = "explicit Taylor coefficients of the analytic two-mode projection"
RUN_DIRECTORY = "analytic_series"
AXES = ("spacing", "contrast", "length", "wavelength")


@dataclass(frozen=True, slots=True)
class Taylor:
    """Value and derivatives up to bias order two and geometry order one."""

    value: torch.Tensor | float
    e: torch.Tensor | float = 0.0
    ee: torch.Tensor | float = 0.0
    g: torch.Tensor | float = 0.0
    eg: torch.Tensor | float = 0.0
    eeg: torch.Tensor | float = 0.0

    def components(self):
        return self.value, self.e, self.ee, self.g, self.eg, self.eeg

    def __add__(self, other):
        if not isinstance(other, Taylor):
            return Taylor(self.value + other, self.e, self.ee, self.g, self.eg, self.eeg)
        return Taylor(*(a + b for a, b in zip(self.components(), other.components(), strict=True)))

    __radd__ = __add__

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        if not isinstance(other, Taylor):
            return Taylor(*(x * other for x in self.components()))
        a, b = self, other
        return Taylor(
            a.value * b.value,
            a.e * b.value + a.value * b.e,
            a.ee * b.value + 2.0 * a.e * b.e + a.value * b.ee,
            a.g * b.value + a.value * b.g,
            a.eg * b.value + a.e * b.g + a.g * b.e + a.value * b.eg,
            a.eeg * b.value + a.g * b.ee + a.ee * b.g + a.value * b.eeg
            + 2.0 * (a.eg * b.e + a.e * b.eg),
        )

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self * (other.power(-1.0) if isinstance(other, Taylor) else 1.0 / other)

    def __rtruediv__(self, other):
        return self.power(-1.0) * other

    def compose(self, value, first, second, third):
        """Scalar chain rule, including the third mixed derivative."""
        return Taylor(
            value,
            first * self.e,
            first * self.ee + second * self.e * self.e,
            first * self.g,
            first * self.eg + second * self.e * self.g,
            first * self.eeg + second * (self.ee * self.g + 2.0 * self.e * self.eg)
            + third * self.e * self.e * self.g,
        )

    def power(self, exponent):
        """Real powers used only on positive square-root and reciprocal inputs."""
        v = self.value
        value = v**exponent
        first = exponent * (v**(exponent - 1.0))
        second = exponent * (exponent - 1.0) * (v**(exponent - 2.0))
        third = exponent * (exponent - 1.0) * (exponent - 2.0) * (v**(exponent - 3.0))
        return self.compose(value, first, second, third)

    def exp(self):
        value = torch.exp(self.value)
        return self.compose(value, value, value, value)

    def expm1(self):
        scale = torch.exp(self.value)
        return self.compose(torch.expm1(self.value), scale, scale, scale)

    def sin(self):
        sine, cosine = torch.sin(self.value), torch.cos(self.value)
        return self.compose(sine, cosine, -sine, -cosine)

    def cos(self):
        sine, cosine = torch.sin(self.value), torch.cos(self.value)
        return self.compose(cosine, -sine, -cosine, sine)

    def bias_only(self):
        return Taylor(self.value, self.e, self.ee)

    def geometry_derivative(self):
        return Taylor(self.g, self.eg, self.eeg)


def choose(condition, left, right):
    """Apply the same nominal branch to all coefficients."""
    return Taylor(*(torch.where(condition, a, b)
                    for a, b in zip(left.components(), right.components(), strict=True)))


def even_root(v):
    """Use the nominal TE0 root and the analytic derivatives of u = V cos(u)."""
    u = slab.EvenRoot.apply(v.value)
    sine, cosine = torch.sin(u), torch.cos(u)
    denominator = 1.0 + v.value * sine
    first = cosine / denominator
    second = -(2.0 * sine * first + v.value * cosine * first.square()) / denominator
    third = -(3.0 * (sine + v.value * cosine * first) * second
              + 3.0 * cosine * first.square() - v.value * sine * first**3) / denominator
    return v.compose(u, first, second, third)


def mode(width, k0, transverse_scale):
    u = even_root(0.5 * transverse_scale * width)
    q = 2.0 * u / width
    decay = transverse_scale * u.sin()
    cosine = u.cos()
    normalization = width / 2.0 + (2.0 * u).sin() / (2.0 * q) + cosine * cosine / decay
    boundary_amplitude = normalization.power(-0.5) * cosine
    energy = ((slab.NREF**2 - slab.NCLAD**2) * k0 * k0 - decay * decay) / (2.0 * slab.NREF * k0)
    return q, decay, boundary_amplitude, energy


def sinhc(z):
    small = z.value.abs() < 0.25
    safe = choose(small, Taylor(1.0), z)
    square = z * z
    series = 1.0 / math.factorial(13)
    for k in range(5, -1, -1):
        series = 1.0 / math.factorial(2 * k + 1) + square * series
    v = safe.value
    sine, cosine = torch.sinh(v), torch.cosh(v)
    exact = safe.compose(
        sine / v,
        (v * cosine - sine) / v**2,
        (v**2 * sine - 2.0 * v * cosine + 2.0 * sine) / v**3,
        (v**3 * cosine - 3.0 * v**2 * sine + 6.0 * v * cosine - 6.0 * sine) / v**4,
    )
    return choose(small, series, exact)


def mode_overlap(gap, left_width, right_width, left, right):
    ql, gl, cl, _ = left
    qr, gr, cr, _ = right
    scale = cl * cr
    left_tail = scale * (-gr * (gap + left_width)).exp() / (gl + gr)
    right_tail = scale * (-gl * (gap + right_width)).exp() / (gl + gr)
    left_core = scale * ((-gr * gap).exp() * (gr + gl)
                         - (-gr * (gap + left_width)).exp() * (gr - gl)) / (gr * gr + ql * ql)
    right_core = scale * ((-gl * gap).exp() * (gl + gr)
                          - (-gl * (gap + right_width)).exp() * (gl - gr)) / (gl * gl + qr * qr)
    z = 0.5 * (gr - gl) * gap
    use_near = z.value.abs() < 20.0
    near = (-0.5 * (gl + gr) * gap).exp() * sinhc(choose(use_near, z, Taylor(0.0)))
    abs_z = choose(z.value >= 0.0, z, -z)
    safe_abs = choose(use_near, Taylor(1.0), abs_z)
    slow = choose(gl.value <= gr.value, gl, gr)
    far = (-slow * gap).exp() * (-(-2.0 * safe_abs).expm1()) / (2.0 * safe_abs)
    overlap = left_tail + right_tail + left_core + right_core + scale * gap * choose(use_near, near, far)
    return overlap, left_core + right_core


def tail_power(amplitude, decay, gap, other_width):
    rate = 2.0 * decay
    return amplitude * amplitude * (-rate * gap).exp() * (-(-rate * other_width).expm1()) / rate


def projection_series(geometry, coordinate, nominal, axis):
    """Return (H coefficients, first derivative, second derivative) at zero bias."""
    if axis not in AXES:
        raise ValueError(f"Unknown device-error axis: {axis}")
    if axis == "length":
        if nominal is None:
            raise ValueError("Length sensitivities need the nominal projected controls")
        return nominal, nominal * nominal.new_tensor([0.01, 0.0, 0.01]), torch.zeros_like(nominal)

    distance, half_width, distance_xi, half_width_xi = geometry
    if bool(((half_width.abs() >= 2.0) | (distance <= 2.0)).any().detach()):
        raise ValueError("Analytic sensitivities require positive widths and nonoverlapping cores")
    # dS/dg = -2*x_center,xi*dS/dD + h,xi*dS/dw0. For the two centerline
    # segments, -2*x_center,xi equals -D,xi on the left and +D,xi on the right.
    direction = torch.where(coordinate < 0.5, -distance_xi, distance_xi)
    separation = Taylor(distance, e=0.1 if axis == "spacing" else 0.0, g=direction)
    mean = Taylor(distance.new_full(distance.shape, 2.0), g=half_width_xi)
    wl, wr = mean + half_width, mean - half_width
    gap = separation - mean

    reference_k0 = distance.new_tensor(slab.K0)
    ratio = (0.01 * slab.K0 / (2.0 * math.pi)) if axis == "wavelength" else 0.0
    k0 = Taylor(reference_k0, e=-ratio * reference_k0, ee=2.0 * ratio**2 * reference_k0)
    dn = 0.01 * (slab.NCORE - slab.NCLAD) if axis == "contrast" else 0.0
    na2 = Taylor(distance.new_tensor(slab.NA2), e=2.0 * slab.NCORE * dn, ee=2.0 * dn**2)
    transverse_scale = k0 * na2.power(0.5)

    left, right = mode(wl, k0, transverse_scale), mode(wr, k0, transverse_scale)
    overlap, core_sum = mode_overlap(gap, wl, wr, left, right)
    connection = overlap.geometry_derivative()
    overlap = overlap.bias_only()
    denominator = 1.0 - overlap * overlap
    den_root_inverse = denominator.power(-0.5)
    _, gl, cl, el = (term.bias_only() for term in left)
    _, gr, cr, er = (term.bias_only() for term in right)
    tail_l = tail_power(cl, gl, gap.bias_only(), wr.bias_only())
    tail_r = tail_power(cr, gr, gap.bias_only(), wl.bias_only())
    potential = k0 * na2 / (2.0 * slab.NREF)
    x = slab.LUM * potential * (core_sum.bias_only() - overlap * (tail_l + tail_r)) / denominator
    y = connection * den_root_inverse
    delta = slab.LUM * (er - el + potential * (tail_l - tail_r)) * den_root_inverse
    controls = tuple(torch.stack([getattr(term, name) for term in (x, y, delta)], dim=-1)
                     for name in ("value", "e", "ee"))
    if nominal is not None and controls[0].shape != nominal.shape:
        raise ValueError(f"Analytic response shape {controls[0].shape} differs from {nominal.shape}")
    return controls
