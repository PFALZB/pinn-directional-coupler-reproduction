"""Differentiable Torch implementation of the supplied MATLAB scalar FD-BPM.

Physics contract
----------------
The forward pass follows ``splitting_2waveguides_from_csv.m`` and its Python
reproduction: midpoint controls are resampled with PCHIP, mapped with the
corrected ``Omega/(2Z), Delta/(2Z)`` convention, converted to the same bent
two-guide geometry, propagated by the same Crank--Nicolson FD-BPM with the
same transparent boundary condition, and scored with MATLAB's raw right-mode
overlap ``effR`` at the penultimate longitudinal plane.  Four physical error
coordinates are supported: spacing in micrometres, and fractional changes of
core--cladding contrast, wavelength, or device length.  Length errors stretch
the nominal geometry in ``z`` without remapping the controls using the changed
length, matching the independent NumPy/MATLAB-style robustness scan.

MATLAB samples an abrupt core boundary on a fixed transverse grid.  That
discrete indicator has zero derivative almost everywhere.  ``hard_forward``
therefore keeps the exact sampled core/cladding profile in the forward pass
while using the cell-overlap fraction only as a shape-gradient estimator in
the backward pass.  The forward observable remains directly comparable with
the NumPy/MATLAB implementation; gradient validity must be checked against
finite perturbations of that implementation before a control is accepted.
``tbc_gradient_mode='full'`` is available for diagnosing the complete
transparent-boundary derivative; the legacy/default ``'detached'`` mode keeps
the previously used stop-gradient at the field-ratio boundary wave numbers.
``boundary_condition='zero_ghost'`` omits the adaptive TBC correction and uses
fixed zero exterior ghost points.  Together with ``hard_forward=False`` this
defines one forward/backward-consistent surrogate whose physical adequacy must
be checked against the wider-window MATLAB-TBC reference.
``'absorbing'`` adds a fixed differentiable fourth-order attenuation mask in
the outer part of that zero-ghost domain to suppress boundary reflections.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.linalg import eigh_tridiagonal, solve_banded
from scipy.sparse import bmat, csc_matrix, diags
from scipy.sparse.linalg import spsolve
import torch


SUPPORTED_ERROR_KINDS = (
    "spacing",
    "index_contrast",
    "wavelength",
    "device_length",
)


@dataclass(frozen=True)
class MatlabAlignedTorchBPMConfig:
    """Physical constants and differentiable training-grid settings."""

    device_length_m: float = 2.0e-3
    core_index: float = 1.516246
    cladding_index: float = 1.5
    reference_index: float = 1.49575
    wavelength_m: float = 1.55e-6
    transverse_window_m: float = 20.0e-6
    transverse_points: int = 801
    longitudinal_steps: int = 801
    nominal_width_m: float = 2.0e-6
    coupling_at_reference_per_m: float = 21478.0
    reference_separation_um: float = 2.0
    coupling_decay_per_um: float = 0.578
    detuning_offset_per_m: float = 0.8289
    detuning_per_width_m2: float = 14372.0e6
    convention_scale: float = 0.5
    hard_forward: bool = True
    tbc_gradient_mode: str = "detached"
    boundary_condition: str = "matlab_tbc"
    absorber_fraction: float = 0.2
    absorber_strength: float = 30.0

    def manifest(self) -> dict[str, object]:
        return asdict(self)


def _trapz_unit(values: torch.Tensor) -> torch.Tensor:
    """Match MATLAB ``trapz(y)`` with unit sample spacing."""

    return torch.trapezoid(values, dim=-1)


class _DominantTridiagonalMode(torch.autograd.Function):
    """Largest-eigenvalue mode of a real symmetric tridiagonal operator.

    SciPy supplies the O(N) tridiagonal forward eigensolve.  The backward pass
    differentiates the normalized eigenvector implicitly.  For a simple
    eigenpair ``A v = lambda v``, the adjoint is the bordered solve

    ``[[A-lambda I, v], [v.T, 0]] [w, alpha] = [g, 0]``

    and the diagonal derivative is ``-w*v``.  This avoids constructing the
    dense transverse operator while retaining the same eigenvector derivative
    as ``torch.linalg.eigh`` for the non-degenerate fundamental mode.
    """

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        diagonal: torch.Tensor,
        off_diagonal_value: torch.Tensor,
    ) -> torch.Tensor:
        diagonal_array = diagonal.detach().cpu().numpy()
        off_value = float(off_diagonal_value.detach().cpu())
        eigenvalues: list[float] = []
        eigenvectors: list[np.ndarray] = []
        for batch_diagonal in diagonal_array:
            points = batch_diagonal.size
            value, vector = eigh_tridiagonal(
                batch_diagonal,
                np.full(points - 1, off_value),
                select="i",
                select_range=(points - 1, points - 1),
                check_finite=False,
            )
            eigenvalues.append(float(value[0]))
            eigenvectors.append(vector[:, 0])
        values = torch.tensor(
            eigenvalues, dtype=diagonal.dtype, device=diagonal.device
        )
        vectors = torch.from_numpy(np.stack(eigenvectors)).to(
            dtype=diagonal.dtype, device=diagonal.device
        )
        ctx.save_for_backward(diagonal, vectors, values, off_diagonal_value)
        return vectors

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        gradient_output: torch.Tensor,
    ) -> tuple[torch.Tensor, None]:
        diagonal, vectors, eigenvalues, off_diagonal_value = ctx.saved_tensors
        diagonal_array = diagonal.detach().cpu().numpy()
        vectors_array = vectors.detach().cpu().numpy()
        eigenvalues_array = eigenvalues.detach().cpu().numpy()
        gradient_array = gradient_output.detach().cpu().numpy()
        off_value = float(off_diagonal_value.detach().cpu())
        diagonal_gradients: list[np.ndarray] = []
        for batch_diagonal, vector, eigenvalue, gradient in zip(
            diagonal_array,
            vectors_array,
            eigenvalues_array,
            gradient_array,
            strict=True,
        ):
            points = batch_diagonal.size
            projected_gradient = gradient - vector * np.dot(vector, gradient)
            shifted = diags(
                (
                    np.full(points - 1, off_value),
                    batch_diagonal - eigenvalue,
                    np.full(points - 1, off_value),
                ),
                offsets=(-1, 0, 1),
                format="csc",
            )
            vector_column = csc_matrix(vector[:, None])
            bordered = bmat(
                [
                    [shifted, vector_column],
                    [vector_column.T, csc_matrix((1, 1))],
                ],
                format="csc",
            )
            right_hand_side = np.concatenate((projected_gradient, [0.0]))
            adjoint = spsolve(bordered, right_hand_side)[:-1]
            diagonal_gradients.append(-adjoint * vector)
        return (
            torch.from_numpy(np.stack(diagonal_gradients)).to(
                dtype=diagonal.dtype, device=diagonal.device
            ),
            None,
        )


def dominant_tridiagonal_mode(
    diagonal: torch.Tensor, off_diagonal_value: torch.Tensor
) -> torch.Tensor:
    """Return the Euclidean-normalized dominant tridiagonal eigenvector."""

    return _DominantTridiagonalMode.apply(diagonal, off_diagonal_value)


def _pchip_slopes(values: torch.Tensor) -> torch.Tensor:
    """Return Fritsch--Carlson PCHIP slopes for a uniformly spaced grid."""

    if values.ndim != 1 or values.numel() < 3:
        raise ValueError("PCHIP requires at least three one-dimensional samples")
    secant = values[1:] - values[:-1]
    left = secant[:-1]
    right = secant[1:]
    same_sign = (left * right) > 0.0
    interior = torch.where(
        same_sign,
        2.0 * left * right / torch.where(same_sign, left + right, torch.ones_like(left)),
        torch.zeros_like(left),
    )

    first = 0.5 * (3.0 * secant[0] - secant[1])
    first = torch.where(first * secant[0] <= 0.0, torch.zeros_like(first), first)
    first = torch.where(
        (secant[0] * secant[1] < 0.0) & (torch.abs(first) > 3.0 * torch.abs(secant[0])),
        3.0 * secant[0],
        first,
    )
    last = 0.5 * (3.0 * secant[-1] - secant[-2])
    last = torch.where(last * secant[-1] <= 0.0, torch.zeros_like(last), last)
    last = torch.where(
        (secant[-1] * secant[-2] < 0.0) & (torch.abs(last) > 3.0 * torch.abs(secant[-1])),
        3.0 * secant[-1],
        last,
    )
    return torch.cat((first.view(1), interior, last.view(1)))


def pchip_midpoint_resample(values: torch.Tensor, target_tau: torch.Tensor) -> torch.Tensor:
    """Differentiably reproduce midpoint PCHIP plus MATLAB endpoint clamping."""

    samples = values.numel()
    slopes = _pchip_slopes(values)
    scaled = target_tau * samples - 0.5
    interval = torch.floor(scaled).to(torch.long).clamp(0, samples - 2)
    local = (scaled - interval.to(values.dtype)).clamp(0.0, 1.0)
    y0 = values[interval]
    y1 = values[interval + 1]
    m0 = slopes[interval]
    m1 = slopes[interval + 1]
    local2 = local.square()
    local3 = local2 * local
    interpolated = (
        (2.0 * local3 - 3.0 * local2 + 1.0) * y0
        + (local3 - 2.0 * local2 + local) * m0
        + (-2.0 * local3 + 3.0 * local2) * y1
        + (local3 - local2) * m1
    )
    first_midpoint = 0.5 / samples
    last_midpoint = 1.0 - first_midpoint
    return torch.where(
        target_tau < first_midpoint,
        values[0],
        torch.where(target_tau > last_midpoint, values[-1], interpolated),
    )


def _rectangle_occupancy(
    coordinate: torch.Tensor,
    center: torch.Tensor,
    width: torch.Tensor,
    *,
    hard_forward: bool,
) -> torch.Tensor:
    """Return a hard rectangular core with a subcell shape derivative."""

    dx = coordinate[1] - coordinate[0]
    coordinate = coordinate.view(*([1] * center.ndim), -1)
    left_edge = center[..., None] - 0.5 * width[..., None]
    right_edge = center[..., None] + 0.5 * width[..., None]
    cell_left = coordinate - 0.5 * dx
    cell_right = coordinate + 0.5 * dx
    overlap = (
        torch.minimum(cell_right, right_edge)
        - torch.maximum(cell_left, left_edge)
    ).clamp(0.0, dx)
    subcell = overlap / dx
    if not hard_forward:
        return subcell
    hard = ((coordinate >= left_edge) & (coordinate <= right_edge)).to(subcell.dtype)
    return hard.detach() + subcell - subcell.detach()


def _index_from_guides(
    coordinate: torch.Tensor,
    left_center: torch.Tensor,
    right_center: torch.Tensor,
    left_width: torch.Tensor,
    right_width: torch.Tensor,
    core_index: torch.Tensor,
    config: MatlabAlignedTorchBPMConfig,
) -> torch.Tensor:
    left = _rectangle_occupancy(
        coordinate, left_center, left_width, hard_forward=config.hard_forward
    )
    right = _rectangle_occupancy(
        coordinate, right_center, right_width, hard_forward=config.hard_forward
    )
    occupancy = 1.0 - (1.0 - left) * (1.0 - right)
    # The Helmholtz/FD-BPM operator contains n^2.  Fractional boundary cells
    # must therefore average n^2 rather than n; for hard occupancies the two
    # representations are exactly identical.
    index_squared = config.cladding_index**2 + (
        core_index[..., None].square() - config.cladding_index**2
    ) * occupancy
    return torch.sqrt(index_squared)


def _single_guide_index(
    coordinate: torch.Tensor,
    center: torch.Tensor,
    width: torch.Tensor,
    core_index: torch.Tensor,
    config: MatlabAlignedTorchBPMConfig,
) -> torch.Tensor:
    occupancy = _rectangle_occupancy(
        coordinate, center, width, hard_forward=config.hard_forward
    )
    index_squared = config.cladding_index**2 + (
        core_index[..., None].square() - config.cladding_index**2
    ) * occupancy
    return torch.sqrt(index_squared)


def _fundamental_mode(
    index_profile: torch.Tensor,
    coordinate: torch.Tensor,
    wavelength_m: torch.Tensor,
    config: MatlabAlignedTorchBPMConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return MATLAB-compatible raw and launch-normalized slab modes."""

    points = index_profile.shape[-1]
    dx = coordinate[1] - coordinate[0]
    k0 = 2.0 * torch.pi / wavelength_m
    diagonal = k0[..., None].square() * index_profile.square() - 2.0 / dx.square()
    raw = dominant_tridiagonal_mode(diagonal, 1.0 / dx.square())
    normalized = raw / torch.sqrt(
        torch.clamp(_trapz_unit(raw.square()), min=1.0e-30)
    )[..., None]
    return raw, normalized


def _geometry_from_controls(
    rabi_frequency_tau: torch.Tensor,
    detuning_tau: torch.Tensor,
    spacing_errors_um: torch.Tensor,
    config: MatlabAlignedTorchBPMConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tau = torch.linspace(
        0.0,
        1.0,
        config.longitudinal_steps,
        dtype=rabi_frequency_tau.dtype,
        device=rabi_frequency_tau.device,
    )
    omega_tau_z = pchip_midpoint_resample(rabi_frequency_tau, tau)
    detuning_tau_z = pchip_midpoint_resample(detuning_tau, tau)
    omega_per_m = config.convention_scale * omega_tau_z / config.device_length_m
    detuning_per_m = config.convention_scale * detuning_tau_z / config.device_length_m
    separation = (
        config.reference_separation_um
        - torch.log(torch.clamp(omega_per_m, min=torch.finfo(omega_per_m.dtype).tiny)
                    / config.coupling_at_reference_per_m)
        / config.coupling_decay_per_um
    ) * 1.0e-6
    separation = separation.unsqueeze(0) + spacing_errors_um[:, None] * 1.0e-6
    width_difference = (
        detuning_per_m + config.detuning_offset_per_m
    ) / config.detuning_per_width_m2
    left_width = (config.nominal_width_m + width_difference).unsqueeze(0).expand_as(separation)
    right_width = (config.nominal_width_m - width_difference).unsqueeze(0).expand_as(separation)
    middle = separation[:, (config.longitudinal_steps - 1) // 2]
    steps = torch.arange(config.longitudinal_steps, device=separation.device)
    right_half = steps + 1 >= config.longitudinal_steps / 2
    left_center = torch.where(
        right_half[None, :],
        -separation + 0.5 * middle[:, None],
        -0.5 * middle[:, None],
    )
    right_center = torch.where(
        right_half[None, :],
        0.5 * middle[:, None],
        separation - 0.5 * middle[:, None],
    )
    return left_center, right_center, left_width, right_width


class _TridiagonalSolve(torch.autograd.Function):
    """SciPy tridiagonal solve with the exact implicit-solve adjoint.

    The off-diagonals are the fixed MATLAB values ``-1``.  Only the complex
    diagonal and right-hand side need gradients.  The backward identity is
    ``bar_b=A^{-H} bar_x`` and ``bar_diag=-bar_b*conj(x)``.
    """

    @staticmethod
    def _solve(diagonal: torch.Tensor, right_hand_side: torch.Tensor) -> torch.Tensor:
        diagonal_array = diagonal.detach().resolve_conj().cpu().numpy()
        rhs_array = right_hand_side.detach().resolve_conj().cpu().numpy()
        outputs: list[np.ndarray] = []
        for batch_index in range(diagonal_array.shape[0]):
            points = diagonal_array.shape[1]
            banded = np.zeros((3, points), dtype=np.complex128)
            banded[0, 1:] = -1.0
            banded[1, :] = diagonal_array[batch_index]
            banded[2, :-1] = -1.0
            outputs.append(
                solve_banded(
                    (1, 1),
                    banded,
                    rhs_array[batch_index],
                    overwrite_ab=True,
                    overwrite_b=False,
                    check_finite=False,
                )
            )
        return torch.from_numpy(np.stack(outputs)).to(
            device=diagonal.device, dtype=diagonal.dtype
        )

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        diagonal: torch.Tensor,
        right_hand_side: torch.Tensor,
    ) -> torch.Tensor:
        solution = _TridiagonalSolve._solve(diagonal, right_hand_side)
        ctx.save_for_backward(diagonal, solution)
        return solution

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        gradient_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        diagonal, solution = ctx.saved_tensors
        adjoint = _TridiagonalSolve._solve(
            torch.conj(diagonal), gradient_output
        )
        diagonal_gradient = -adjoint * torch.conj(solution)
        return diagonal_gradient, adjoint


def tridiagonal_solve(
    diagonal: torch.Tensor, right_hand_side: torch.Tensor
) -> torch.Tensor:
    """Solve the MATLAB tridiagonal system with a differentiable adjoint."""

    return _TridiagonalSolve.apply(diagonal, right_hand_side)


def _fd_bpm_tbc_step(
    field: torch.Tensor,
    index_profile: torch.Tensor,
    coordinate: torch.Tensor,
    wavelength_m: torch.Tensor,
    device_length_m: torch.Tensor,
    config: MatlabAlignedTorchBPMConfig,
) -> torch.Tensor:
    """Apply the same tridiagonal FD-BPM/TBC update as MATLAB.

    The boundary wave numbers are recomputed exactly in the forward pass.  In
    ``detached`` mode their ratios are stop-gradient quantities, matching the
    original training surrogate.  ``full`` mode retains their complete graph
    for a forward/backward-consistency diagnostic; it can be ill-conditioned
    because both numerator and denominator are exponentially small edge fields.
    """

    _, points = field.shape
    dx = coordinate[1] - coordinate[0]
    dz = device_length_m / (config.longitudinal_steps - 1)
    k0 = 2.0 * torch.pi / wavelength_m
    common = k0[:, None].square() * dx.square() * (
        index_profile.square() - config.reference_index**2
    )
    propagation = (
        1j
        * 4.0
        * k0
        * config.reference_index
        * dx.square()
        / dz
    )[:, None]
    diagonal_a = (2.0 - common + propagation).to(torch.complex128)
    diagonal_b = (-2.0 + common + propagation).to(torch.complex128)
    if config.boundary_condition == "matlab_tbc":
        left_k = torch.log(field[:, 1] / field[:, 0]) / (1j * dx)
        right_k = torch.log(field[:, -1] / field[:, -2]) / (-1j * dx)
        left_k = torch.abs(left_k.real) + 1j * left_k.imag
        right_k = torch.abs(right_k.real) + 1j * right_k.imag
        if config.tbc_gradient_mode == "detached":
            left_k = left_k.detach()
            right_k = right_k.detach()
        elif config.tbc_gradient_mode != "full":
            raise ValueError(
                "tbc_gradient_mode must be either 'detached' or 'full'"
            )
        left_correction = torch.exp(-1j * left_k * dx)
        right_correction = torch.exp(-1j * right_k * dx)
    elif config.boundary_condition in ("zero_ghost", "absorbing"):
        left_correction = torch.zeros_like(k0, dtype=torch.complex128)
        right_correction = torch.zeros_like(k0, dtype=torch.complex128)
    else:
        raise ValueError(
            "boundary_condition must be 'matlab_tbc', 'zero_ghost', or 'absorbing'"
        )
    edge_left = torch.nn.functional.one_hot(
        torch.tensor(0, device=field.device), points
    ).to(diagonal_a.dtype)
    edge_right = torch.nn.functional.one_hot(
        torch.tensor(points - 1, device=field.device), points
    ).to(diagonal_a.dtype)
    diagonal_a = diagonal_a - left_correction[:, None] * edge_left - right_correction[:, None] * edge_right
    diagonal_b = diagonal_b + left_correction[:, None] * edge_left + right_correction[:, None] * edge_right
    rhs = diagonal_b * field
    rhs = rhs + torch.nn.functional.pad(field[:, 1:], (0, 1))
    rhs = rhs + torch.nn.functional.pad(field[:, :-1], (1, 0))
    return tridiagonal_solve(diagonal_a, rhs)


def _physical_error_parameters(
    error_values: torch.Tensor,
    error_kind: str,
    config: MatlabAlignedTorchBPMConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map one error coordinate to the physical BPM parameters.

    ``spacing`` values are in micrometres.  The other coordinates are
    fractional errors: ``0.1`` means +10% contrast, wavelength, or length.
    The core index changes at fixed cladding index, wavelength changes at fixed
    refractive indices (no material dispersion), and length changes only the
    propagation step of the nominal geometry.
    """

    if error_kind not in SUPPORTED_ERROR_KINDS:
        raise ValueError(
            f"error_kind must be one of {SUPPORTED_ERROR_KINDS}, got {error_kind!r}"
        )
    zeros = torch.zeros_like(error_values)
    spacing_errors_um = error_values if error_kind == "spacing" else zeros
    contrast_error = error_values if error_kind == "index_contrast" else zeros
    wavelength_error = error_values if error_kind == "wavelength" else zeros
    length_error = error_values if error_kind == "device_length" else zeros
    nominal_contrast = config.core_index - config.cladding_index
    core_index = config.cladding_index + nominal_contrast * (1.0 + contrast_error)
    wavelength_m = config.wavelength_m * (1.0 + wavelength_error)
    device_length_m = config.device_length_m * (1.0 + length_error)
    if torch.any(core_index <= config.cladding_index):
        raise ValueError("index-contrast error must keep the core index above cladding")
    if torch.any(wavelength_m <= 0.0):
        raise ValueError("wavelength error produces a nonpositive wavelength")
    if torch.any(device_length_m <= 0.0):
        raise ValueError("device-length error produces a nonpositive length")
    return spacing_errors_um, core_index, wavelength_m, device_length_m


def target_mode_efficiency_for_error(
    rabi_frequency_tau: torch.Tensor,
    detuning_tau: torch.Tensor,
    error_values: torch.Tensor,
    error_kind: str,
    config: MatlabAlignedTorchBPMConfig,
) -> torch.Tensor:
    """Return MATLAB ``effR`` for a batch of one physical error coordinate."""

    if rabi_frequency_tau.ndim != 1 or detuning_tau.ndim != 1:
        raise ValueError("controls must be one-dimensional midpoint samples")
    if rabi_frequency_tau.shape != detuning_tau.shape:
        raise ValueError("Rabi and detuning controls must share a grid")
    if rabi_frequency_tau.dtype != torch.float64:
        raise TypeError("float64 controls are required")
    error_values = error_values.to(
        dtype=rabi_frequency_tau.dtype, device=rabi_frequency_tau.device
    )
    if error_values.ndim != 1:
        raise ValueError("error values must be a one-dimensional batch")
    spacing_errors_um, core_index, wavelength_m, device_length_m = (
        _physical_error_parameters(error_values, error_kind, config)
    )
    coordinate = torch.linspace(
        -0.5 * config.transverse_window_m,
        0.5 * config.transverse_window_m,
        config.transverse_points,
        dtype=rabi_frequency_tau.dtype,
        device=rabi_frequency_tau.device,
    )
    absorbing_mask: torch.Tensor | None = None
    if config.boundary_condition == "absorbing":
        if not 0.0 < config.absorber_fraction < 0.5:
            raise ValueError("absorber_fraction must lie in (0, 0.5)")
        if config.absorber_strength <= 0.0:
            raise ValueError("absorber_strength must be positive")
        half_window = 0.5 * config.transverse_window_m
        absorber_start = half_window * (1.0 - 2.0 * config.absorber_fraction)
        absorber_coordinate = (
            (torch.abs(coordinate) - absorber_start)
            / (half_window - absorber_start)
        ).clamp(0.0, 1.0)
        absorbing_mask = torch.exp(
            -config.absorber_strength
            * absorber_coordinate.pow(4)
            / (config.longitudinal_steps - 1)
        ).to(torch.complex128)
    left_center, right_center, left_width, right_width = _geometry_from_controls(
        rabi_frequency_tau, detuning_tau, spacing_errors_um, config
    )
    middle = (config.longitudinal_steps - 1) // 2
    input_index = _single_guide_index(
        coordinate,
        -0.5 * (right_center[:, middle] - left_center[:, middle]),
        left_width[:, 0],
        core_index,
        config,
    )
    _, field = _fundamental_mode(input_index, coordinate, wavelength_m, config)
    field = field.to(torch.complex128)
    output_index = config.longitudinal_steps - 2
    output_field = field
    for step in range(1, config.longitudinal_steps):
        index_previous = _index_from_guides(
            coordinate, left_center[:, step - 1], right_center[:, step - 1],
            left_width[:, step - 1], right_width[:, step - 1], core_index, config,
        )
        index_current = _index_from_guides(
            coordinate, left_center[:, step], right_center[:, step],
            left_width[:, step], right_width[:, step], core_index, config,
        )
        field = _fd_bpm_tbc_step(
            field,
            0.5 * (index_previous + index_current),
            coordinate,
            wavelength_m,
            device_length_m,
            config,
        )
        if absorbing_mask is not None:
            field = field * absorbing_mask[None, :]
        if step == output_index:
            output_field = field
    output_index_profile = _single_guide_index(
        coordinate,
        right_center[:, output_index],
        right_width[:, output_index],
        core_index,
        config,
    )
    raw_right_mode, _ = _fundamental_mode(
        output_index_profile, coordinate, wavelength_m, config
    )
    overlap = _trapz_unit(output_field * raw_right_mode.to(torch.complex128))
    return overlap.abs().square()


def target_mode_efficiency(
    rabi_frequency_tau: torch.Tensor,
    detuning_tau: torch.Tensor,
    spacing_errors_um: torch.Tensor,
    config: MatlabAlignedTorchBPMConfig,
) -> torch.Tensor:
    """Backward-compatible MATLAB ``effR`` for spacing error in micrometres."""

    return target_mode_efficiency_for_error(
        rabi_frequency_tau,
        detuning_tau,
        spacing_errors_um,
        "spacing",
        config,
    )


def finite_difference_error_metrics(
    rabi_frequency_tau: torch.Tensor,
    detuning_tau: torch.Tensor,
    error_step: float,
    error_kind: str,
    config: MatlabAlignedTorchBPMConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return efficiency and its first two derivatives at zero error.

    The step is in micrometres for ``spacing`` and is a dimensionless
    fractional change for the other three error coordinates.
    """

    if error_step <= 0.0:
        raise ValueError("error step must be positive")
    errors = torch.tensor(
        [-error_step, 0.0, error_step],
        dtype=rabi_frequency_tau.dtype,
        device=rabi_frequency_tau.device,
    )
    eta_minus, eta_zero, eta_plus = target_mode_efficiency_for_error(
        rabi_frequency_tau, detuning_tau, errors, error_kind, config
    )
    gradient = (eta_plus - eta_minus) / (2.0 * error_step)
    curvature = (eta_plus - 2.0 * eta_zero + eta_minus) / error_step**2
    return eta_zero, gradient, curvature


def finite_difference_d_metrics(
    rabi_frequency_tau: torch.Tensor,
    detuning_tau: torch.Tensor,
    spacing_step_um: float,
    config: MatlabAlignedTorchBPMConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``eta(0)``, first D derivative and second D derivative."""

    return finite_difference_error_metrics(
        rabi_frequency_tau,
        detuning_tau,
        spacing_step_um,
        "spacing",
        config,
    )
