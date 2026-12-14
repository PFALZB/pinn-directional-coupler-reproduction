# PINN directional couplers

Runnable companion code for invariant based design of directional couplers
using analytically differentiated device error sensitivities. The workflow
trains the six designs, maps them to waveguide geometries, propagates the
fields with the scalar beam propagation method (BPM), and produces Figures
2–4 using the manuscript layouts.

## Environment

The verified environment was Python 3.14 on Windows with CPU PyTorch. From a
virtual environment, install the dependencies and ensure that PyTorch is
built for your platform.

    python -m pip install -r requirements.txt

## Run the workflow

Run these commands from the repository root. Start with the short workflow
check. It runs one optimization step per design and uses smaller BPM grids.

    python reproduce.py all --smoke --workers 2

For the production settings:

    python reproduce.py train --workers 2
    python reproduce.py bpm --workers 2
    python reproduce.py plot

Both modes can run from a separate directory using --work-dir. Keep the
same --work-dir for all stages, and choose a fresh directory when switching
between short and production runs. The production BPM stage evaluates the 80
error points per curve in config/figure4_grid.json and refines samples near
the efficiency threshold. It can take substantial CPU time.

Outputs under work/production/ (or work/smoke/):

| Path | Contents |
| --- | --- |
| training/ | Six locally generated geometry files, projected controls, checkpoints, and logs |
| bpm/ | Six nominal field intensity maps and the error sweeps for the four panels |
| figures/ | Figure 2 geometry profiles, Figure 3 propagation maps, and Figure 4 robustness curves |

## Included inputs

- config/training_config.json contains the shared training parameters.
- config/figure4_grid.json contains the abscissae of the paper's BPM error sweeps.
- The two Tseng reference control profiles under
  source_tree/paper_build_audit_20260921/apl_geometry_revision_20261204/geometry_holdout/controls/
  specify the comparison couplers and the projected real coupling areas.
  The reference reconstruction source is under source_tree/two_level_flip_robust/paper_tseng_redline/scripts/.

The PINNs initialize from seed 9733. The four physical error runs use 50,000
steps and the analytic device response in analytic_device_response.py. The
curvature weight is 1.44e9 for spacing, refractive index contrast, and length,
and 2.88e8 for wavelength. The two birobust comparators use 20,000 and 50,000
steps at the two reference areas. Small finite difference checks in the
training code validate analytic derivatives independently.

The repository contains execution code and input configuration. The short run
checks that the optimization, geometry export, BPM, and plotting steps run
together. Publication efficiency and plateau values require the full runs.
The robustness code regenerates the comparator sweeps with the shared scalar
solver, so values from a fresh run can differ slightly from the archived
curves in the paper, particularly at grid refinement points.
