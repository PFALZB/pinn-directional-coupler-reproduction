# PINN directional couplers

Runnable companion code for invariant based design of directional couplers
using analytically differentiated device error sensitivities. The workflow
trains seven designs (six displayed in Figs. 2 and 3), maps them to waveguide geometries, propagates the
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
between short and production runs. The production BPM stage evaluates 1,290 samples across 16 curves. Each curve has 80 samples except the
wavelength reference (90). Grid entries are [solver parameter, display offset].
Figs. 3 and 4 use an 80 um window, 2.5 nm transverse pitch and 0.25 um
longitudinal step (8,000 steps at nominal length). It can take substantial CPU time.

Outputs under work/production/ (or work/smoke/):

| Path | Contents |
| --- | --- |
| training/ | Seven locally generated geometry files, projected controls, checkpoints, and logs |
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

Panels (a) through (d) of Figs. 2 and 3 show the individual designs,
(e) the higher-area birobust design and (f) the joint design. Fig. 4
uses the lower-area birobust design for wavelength only. The green curve
uses a single joint geometry for all four perturbations. Its training runs
50,000 steps at area 2.166 pi with squared curvature weights 3.6e8,
3.6e8, 7.2e7 and 7.2e8 for separation (100 nm), contrast (1%),
wavelength (10 nm) and length (1%). Fresh training may vary across machines.
The smoke run tests execution only.

## Appendix C

    python appendix_c.py

This independent check uses config/appendix_profiles.npz, containing
20 nominal geometries at 3,200 midpoint nodes. Each array holds separation,
half-width difference (um), then their derivatives in normalized distance.
It recomputes projected Hamiltonian derivatives and integrates the first-order
response with two Gauss nodes per slice. The script prints Table II and the
two median phase ratios, checks the interference signs and saves 40 rows
to work/appendix_c.csv. The coupling, detuning, C1, C2, C3 and Q columns
include the paper's factor of 1e5. The phase ratio is unscaled.
Blue-Contrast and Blue-Wavelength denote individual designs, Bi-high
and Bi-low the two birobust designs, and Green the joint design.
