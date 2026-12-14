"""Python reproduction of ``splitting_2waveguides_from_csv.m``.

Physics contract
----------------
Model:
    Scalar, paraxial 1D finite-difference beam propagation through two
    longitudinally varying slab waveguides.  The Crank-Nicolson/TBC update,
    empirical control-to-geometry fits, grids, and launch convention reproduce
    the supplied MATLAB files.
Controls and units:
    The input CSV stores piecewise-constant controls on normalized coordinate
    tau in [0, 1].  ``matlab`` mode applies Omega_z=Omega_tau/Z and
    Delta_z=Delta_tau/Z exactly as the supplied MATLAB script.  ``matched``
    mode applies the candidate factor 1/2 required when the empirical fit
    parameters denote the off-diagonal coupling and half propagation-constant
    mismatch of the standard coupled-mode Hamiltonian.
Approximations:
    Scalar weak-guidance BPM, empirical local geometry fits, no radiation-mode
    or vector-polarization calibration, and the same finite transverse window
    as the MATLAB program.
Inputs and outputs:
    Reads all six protocols from ``all_controls_tau_dynamics.csv`` and writes a
    six-column diagnostic PNG plus a CSV of endpoint and geometry metrics.
    The optional physical-robustness run holds the corrected reference geometry
    fixed while scanning spacing, index contrast, wavelength, and longitudinal
    scale; it writes an independent figure and CSV without replacing baseline
    results.  The channel-matched robustness run instead maps fractional Rabi
    error to a uniform spacing shift and additive detuning error to an
    antisymmetric width shift, then tests only the protocols optimized for the
    corresponding error channel (plus a two-dimensional joint-error scan).
    A Tseng-channel run retains four protocols per physical sweep: the two
    designs relevant to the paper's dominant error channel and the two joint-
    error designs.
Purpose:
    Exploratory code-to-code validation only.  It is not publication-grade
    evidence that the empirical geometry realizes the requested Hamiltonian.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.linalg import eigh_tridiagonal, solve_banded


DEFAULT_CSV = Path(
    "two_level_flip_robust/experimental_handoff_area_matched_controls/"
    "normalized_time_exports/all_controls_tau_dynamics.csv"
)


@dataclass(frozen=True)
class SimulationConfig:
    """Physical and numerical settings copied from the MATLAB program."""

    device_length: float = 2e-3
    input_guide: str = "L"
    resample_mode: str = "pchip"
    points_per_interval: int = 4
    core_index: float = 1.516246
    cladding_index: float = 1.5
    reference_index: float = 1.49575
    wavelength: float = 1.55e-6
    transverse_window: float = 20e-6
    transverse_step: float = 0.025e-6
    requested_longitudinal_step: float = 2e-6
    nominal_width: float = 2e-6
    coupling_at_reference: float = 21478.0
    reference_separation_um: float = 2.0
    coupling_decay_per_um: float = 0.578
    detuning_offset: float = 0.8289
    detuning_per_width_m: float = 14372e6


@dataclass(frozen=True)
class Protocol:
    """One piecewise-constant normalized-time control protocol."""

    protocol_id: str
    interval_index: np.ndarray
    tau_midpoint: np.ndarray
    interval_width_tau: np.ndarray
    rabi_frequency_tau: np.ndarray
    detuning_tau: np.ndarray


@dataclass
class SimulationResult:
    """Controls, mapped geometry, BPM intensity, and diagnostic observables."""

    protocol: Protocol
    z: np.ndarray
    x: np.ndarray
    rabi_frequency_tau_z: np.ndarray
    detuning_tau_z: np.ndarray
    separation: np.ndarray
    width_difference: np.ndarray
    left_width: np.ndarray
    right_width: np.ndarray
    left_center: np.ndarray
    right_center: np.ndarray
    intensity: np.ndarray
    matlab_left_power: np.ndarray
    matlab_right_power: np.ndarray
    ideal_target_population: float
    matlab_eff_left: float
    matlab_eff_right: float
    normalized_eff_left: float
    normalized_eff_right: float
    final_field_norm: float
    # Optional complex field snapshots for mode-subspace diagnostics.  These
    # are omitted by default to preserve the memory footprint of ordinary BPM
    # validation runs.
    field_samples: np.ndarray | None = None
    field_sample_indices: np.ndarray | None = None


@dataclass(frozen=True)
class CoupledModeDiagnostic:
    """Requested and locally extracted coupled-mode parameters."""

    tau: np.ndarray
    requested_coupling: np.ndarray
    extracted_coupling: np.ndarray
    requested_detuning: np.ndarray
    extracted_detuning: np.ndarray


@dataclass(frozen=True)
class PhysicalSweep:
    """One device-level perturbation sweep for the scalar BPM model."""

    identifier: str
    axis_label: str
    values: np.ndarray


@dataclass(frozen=True)
class RobustnessRecord:
    """One target-port result from a physical-parameter BPM sweep."""

    sweep_id: str
    protocol_id: str
    value: float
    target_fidelity: float
    final_field_norm: float


@dataclass(frozen=True)
class ChannelMatchedRecord:
    """One BPM result with errors mapped to the optimized control channels."""

    test_family: str
    protocol_id: str
    fractional_rabi_error: float
    detuning_offset_over_pi: float
    spacing_offset_um: float
    differential_width_offset_nm: float
    target_fidelity: float
    final_field_norm: float


def load_protocols(csv_path: Path) -> list[Protocol]:
    """Load protocols while preserving their first-appearance CSV order."""

    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows found in {csv_path}")

    protocol_ids = list(dict.fromkeys(row["protocol_id"] for row in rows))
    protocols: list[Protocol] = []
    for protocol_id in protocol_ids:
        selected = [row for row in rows if row["protocol_id"] == protocol_id]
        selected.sort(key=lambda row: int(row["interval_index_0based"]))
        protocols.append(
            Protocol(
                protocol_id=protocol_id,
                interval_index=np.array(
                    [int(row["interval_index_0based"]) for row in selected],
                    dtype=int,
                ),
                tau_midpoint=np.array(
                    [float(row["tau_midpoint"]) for row in selected]
                ),
                interval_width_tau=np.array(
                    [float(row["interval_width_tau"]) for row in selected]
                ),
                rabi_frequency_tau=np.array(
                    [float(row["rabi_frequency_tau"]) for row in selected]
                ),
                detuning_tau=np.array(
                    [float(row["detuning_tau"]) for row in selected]
                ),
            )
        )
    return protocols


def exact_two_level_target(protocol: Protocol) -> float:
    """Return MATLAB-script ideal target population for an input left state."""

    state = np.array([1.0 + 0.0j, 0.0 + 0.0j])
    for omega, detuning, width in zip(
        protocol.rabi_frequency_tau,
        protocol.detuning_tau,
        protocol.interval_width_tau,
        strict=True,
    ):
        gap = float(np.hypot(omega, detuning))
        if gap == 0.0:
            continue
        angle = 0.5 * gap * width
        hamiltonian_direction = np.array(
            [[-detuning, omega], [omega, detuning]], dtype=complex
        ) / gap
        propagator = (
            np.cos(angle) * np.eye(2)
            - 1j * np.sin(angle) * hamiltonian_direction
        )
        state = propagator @ state
    return float(abs(state[1]) ** 2)


def build_longitudinal_grid(
    protocol: Protocol, config: SimulationConfig
) -> tuple[np.ndarray, float]:
    """Construct the same interval-resolving z grid as the MATLAB script."""

    max_step = config.device_length / (
        len(protocol.tau_midpoint) * config.points_per_interval
    )
    longitudinal_step = min(config.requested_longitudinal_step, max_step)
    number_of_steps = round(config.device_length / longitudinal_step)
    longitudinal_step = config.device_length / number_of_steps
    z = np.linspace(0.0, config.device_length, number_of_steps + 1)
    return z, longitudinal_step


def resample_protocol(
    protocol: Protocol, tau_z: np.ndarray, method: str
) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce MATLAB hold, linear, or pchip midpoint resampling."""

    if method == "hold":
        edges = np.concatenate(([0.0], np.cumsum(protocol.interval_width_tau)))
        edges /= edges[-1]
        indices = np.searchsorted(edges, tau_z, side="right") - 1
        indices = np.clip(indices, 0, len(protocol.tau_midpoint) - 1)
        return (
            protocol.rabi_frequency_tau[indices],
            protocol.detuning_tau[indices],
        )

    if method == "linear":
        omega = np.interp(
            tau_z,
            protocol.tau_midpoint,
            protocol.rabi_frequency_tau,
        )
        detuning = np.interp(
            tau_z,
            protocol.tau_midpoint,
            protocol.detuning_tau,
        )
        return omega, detuning

    if method != "pchip":
        raise ValueError("resample method must be 'hold', 'linear', or 'pchip'")

    omega = PchipInterpolator(
        protocol.tau_midpoint,
        protocol.rabi_frequency_tau,
        extrapolate=True,
    )(tau_z)
    detuning = PchipInterpolator(
        protocol.tau_midpoint,
        protocol.detuning_tau,
        extrapolate=True,
    )(tau_z)
    before = tau_z < protocol.tau_midpoint[0]
    after = tau_z > protocol.tau_midpoint[-1]
    omega[before] = protocol.rabi_frequency_tau[0]
    omega[after] = protocol.rabi_frequency_tau[-1]
    detuning[before] = protocol.detuning_tau[0]
    detuning[after] = protocol.detuning_tau[-1]
    return omega, detuning


def map_controls_to_geometry(
    omega_tau_z: np.ndarray,
    detuning_tau_z: np.ndarray,
    config: SimulationConfig,
    convention_scale: float,
    normalization_length: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply the supplied empirical Omega-to-D and Delta-to-width fits.

    ``normalization_length`` is the reference device length used to map the
    dimensionless control into a physical geometry.  It stays fixed during a
    longitudinal-stretch scan so that scan changes physical interaction time,
    rather than silently redesigning the coupler.
    """

    if normalization_length is None:
        normalization_length = config.device_length
    omega_per_m = convention_scale * omega_tau_z / normalization_length
    detuning_per_m = (
        convention_scale * detuning_tau_z / normalization_length
    )
    positive_omega = np.maximum(omega_per_m, np.finfo(float).tiny)
    separation = (
        config.reference_separation_um
        - np.log(positive_omega / config.coupling_at_reference)
        / config.coupling_decay_per_um
    ) * 1e-6
    width_difference = (
        detuning_per_m + config.detuning_offset
    ) / config.detuning_per_width_m
    left_width = config.nominal_width + width_difference
    right_width = config.nominal_width - width_difference
    return separation, width_difference, left_width, right_width


def build_index_profile(
    x: np.ndarray,
    separation: np.ndarray,
    left_width: np.ndarray,
    right_width: np.ndarray,
    config: SimulationConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reproduce ``gen_2couple_v2.m`` and return centers plus index grid."""

    zsteps = separation.size
    middle_separation = separation[(zsteps - 1) // 2]
    right_half = np.arange(zsteps) + 1 >= zsteps / 2
    left_center = np.where(
        right_half,
        -separation + middle_separation / 2,
        -middle_separation / 2,
    )
    right_center = np.where(
        right_half,
        middle_separation / 2,
        separation - middle_separation / 2,
    )

    in_left = (
        np.abs(x[:, None] - left_center[None, :])
        <= left_width[None, :] / 2
    )
    in_right = (
        np.abs(x[:, None] - right_center[None, :])
        <= right_width[None, :] / 2
    )
    index = np.where(
        in_left | in_right,
        config.core_index,
        config.cladding_index,
    )
    return index, left_center, right_center


def fundamental_mode(
    index_profile: np.ndarray,
    config: SimulationConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the largest-eigenvalue scalar slab mode, raw and normalized."""

    dx = config.transverse_step
    k0 = 2 * np.pi / config.wavelength
    diagonal = (
        k0**2 * dx**2 * index_profile**2 - 2.0
    ) / dx**2
    off_diagonal = np.ones(index_profile.size - 1) / dx**2
    _, eigenvectors = eigh_tridiagonal(
        diagonal,
        off_diagonal,
        select="i",
        select_range=(index_profile.size - 1, index_profile.size - 1),
        check_finite=False,
    )
    raw_mode = eigenvectors[:, 0]
    normalized_mode = raw_mode / np.sqrt(np.trapezoid(raw_mode**2))
    return raw_mode, normalized_mode


def propagation_constants(
    index_profile: np.ndarray,
    config: SimulationConfig,
    number_of_modes: int,
) -> np.ndarray:
    """Return the largest scalar propagation constants of one cross section."""

    dx = config.transverse_step
    k0 = 2 * np.pi / config.wavelength
    diagonal = (
        k0**2 * dx**2 * index_profile**2 - 2.0
    ) / dx**2
    off_diagonal = np.ones(index_profile.size - 1) / dx**2
    eigenvalues = eigh_tridiagonal(
        diagonal,
        off_diagonal,
        select="i",
        select_range=(
            index_profile.size - number_of_modes,
            index_profile.size - 1,
        ),
        eigvals_only=True,
        check_finite=False,
    )
    return np.sqrt(np.maximum(eigenvalues, 0.0))


def extract_local_coupled_mode_parameters(
    result: SimulationResult,
    config: SimulationConfig,
    convention_scale: float,
    requested_samples: int = 41,
) -> CoupledModeDiagnostic:
    """Extract local detuning and coupling directly from scalar eigenmodes.

    The extraction follows the modal-database logic used in coupled-mode
    reconstruction: Delta=(beta_L-beta_R)/2 for isolated guides and
    kappa=sqrt(rho^2-Delta^2), where rho is half the two-guide supermode
    splitting.  Samples for which either guide lies outside the transverse
    window are excluded.
    """

    sample_indices = np.unique(
        np.rint(
            np.linspace(0, result.z.size - 1, requested_samples)
        ).astype(int)
    )
    tau_values: list[float] = []
    requested_coupling: list[float] = []
    extracted_coupling: list[float] = []
    requested_detuning: list[float] = []
    extracted_detuning: list[float] = []

    half_window = config.transverse_window / 2
    for z_index in sample_indices:
        left_inside = (
            abs(result.left_center[z_index])
            + result.left_width[z_index] / 2
            <= half_window
        )
        right_inside = (
            abs(result.right_center[z_index])
            + result.right_width[z_index] / 2
            <= half_window
        )
        if not (left_inside and right_inside):
            continue

        left_mask = (
            abs(result.x - result.left_center[z_index])
            <= result.left_width[z_index] / 2
        )
        right_mask = (
            abs(result.x - result.right_center[z_index])
            <= result.right_width[z_index] / 2
        )
        left_index = np.where(
            left_mask, config.core_index, config.cladding_index
        )
        right_index = np.where(
            right_mask, config.core_index, config.cladding_index
        )
        combined_index = np.where(
            left_mask | right_mask,
            config.core_index,
            config.cladding_index,
        )

        beta_left = propagation_constants(left_index, config, 1)[-1]
        beta_right = propagation_constants(right_index, config, 1)[-1]
        beta_pair = propagation_constants(combined_index, config, 2)
        local_detuning = 0.5 * (beta_left - beta_right)
        half_splitting = 0.5 * (beta_pair[-1] - beta_pair[-2])
        radicand = half_splitting**2 - local_detuning**2
        local_coupling = np.sqrt(max(radicand, 0.0))

        tau_values.append(result.z[z_index] / config.device_length)
        requested_coupling.append(
            convention_scale
            * result.rabi_frequency_tau_z[z_index]
            / config.device_length
        )
        extracted_coupling.append(local_coupling)
        requested_detuning.append(
            convention_scale
            * result.detuning_tau_z[z_index]
            / config.device_length
        )
        extracted_detuning.append(local_detuning)

    return CoupledModeDiagnostic(
        tau=np.asarray(tau_values),
        requested_coupling=np.asarray(requested_coupling),
        extracted_coupling=np.asarray(extracted_coupling),
        requested_detuning=np.asarray(requested_detuning),
        extracted_detuning=np.asarray(extracted_detuning),
    )


def fd_bpm_tbc_step(
    field: np.ndarray,
    index_profile: np.ndarray,
    longitudinal_step: float,
    config: SimulationConfig,
) -> np.ndarray:
    """One tridiagonal solve equivalent to ``FD_BPM_TBC.m``."""

    dx = config.transverse_step
    k0 = 2 * np.pi / config.wavelength
    common = k0**2 * dx**2 * (
        index_profile**2 - config.reference_index**2
    )
    propagation = (
        1j
        * 4
        * k0
        * config.reference_index
        * dx**2
        / longitudinal_step
    )
    diagonal_a = 2.0 - common + propagation
    diagonal_b = -2.0 + common + propagation

    with np.errstate(divide="ignore", invalid="ignore"):
        left_ratio = field[1] / field[0]
        right_ratio = field[-1] / field[-2]
        left_k = np.log(left_ratio) / (1j * dx)
        right_k = np.log(right_ratio) / (-1j * dx)
    left_k = abs(left_k.real) + 1j * left_k.imag
    right_k = abs(right_k.real) + 1j * right_k.imag
    diagonal_a[0] -= np.exp(-1j * left_k * dx)
    diagonal_a[-1] -= np.exp(-1j * right_k * dx)
    diagonal_b[0] += np.exp(-1j * left_k * dx)
    diagonal_b[-1] += np.exp(-1j * right_k * dx)

    right_hand_side = diagonal_b * field
    right_hand_side[:-1] += field[1:]
    right_hand_side[1:] += field[:-1]

    banded_a = np.zeros((3, field.size), dtype=complex)
    banded_a[0, 1:] = -1.0
    banded_a[1, :] = diagonal_a
    banded_a[2, :-1] = -1.0
    return solve_banded(
        (1, 1),
        banded_a,
        right_hand_side,
        overwrite_ab=True,
        overwrite_b=True,
        check_finite=False,
    )


def simulate_protocol(
    protocol: Protocol,
    config: SimulationConfig,
    convention_scale: float,
    *,
    spacing_offset: float = 0.0,
    differential_width_offset: float = 0.0,
    longitudinal_scale: float = 1.0,
    field_sample_stride: int | None = None,
) -> SimulationResult:
    """Run one protocol with optional physical-device perturbations.

    ``spacing_offset`` is a uniform center-to-center separation shift in m.
    ``differential_width_offset`` adds the stated width to the left arm and
    subtracts it from the right arm, producing an additive detuning error.
    ``longitudinal_scale`` stretches the existing geometry along propagation
    direction while retaining its transverse geometry as a function of tau.
    The latter models a uniform fabrication-scale length error, not a newly
    optimized protocol of a different duration.
    """

    if longitudinal_scale <= 0.0:
        raise ValueError("longitudinal_scale must be positive")
    if field_sample_stride is not None and field_sample_stride < 1:
        raise ValueError("field_sample_stride must be positive or None")
    mapping_length = config.device_length
    run_config = replace(
        config,
        device_length=mapping_length * longitudinal_scale,
    )

    z, longitudinal_step = build_longitudinal_grid(protocol, run_config)
    tau_z = z / run_config.device_length
    omega_tau_z, detuning_tau_z = resample_protocol(
        protocol, tau_z, run_config.resample_mode
    )
    separation, width_difference, left_width, right_width = (
        map_controls_to_geometry(
            omega_tau_z,
            detuning_tau_z,
            run_config,
            convention_scale,
            normalization_length=mapping_length,
        )
    )
    separation = separation + spacing_offset
    width_difference = width_difference + differential_width_offset
    left_width = left_width + differential_width_offset
    right_width = right_width - differential_width_offset
    if np.any(separation <= 0.0):
        raise ValueError("spacing perturbation produces nonpositive separation")
    if np.any(left_width <= 0.0) or np.any(right_width <= 0.0):
        raise ValueError("width perturbation produces a nonpositive width")

    xsteps = (
        round(run_config.transverse_window / run_config.transverse_step) + 1
    )
    x = np.linspace(
        -run_config.transverse_window / 2,
        run_config.transverse_window / 2,
        xsteps,
    )
    index, left_center, right_center = build_index_profile(
        x,
        separation,
        left_width,
        right_width,
        run_config,
    )

    middle_separation = separation[(z.size - 1) // 2]
    left_input_index = np.where(
        np.abs(x + middle_separation / 2) <= left_width[0] / 2,
        run_config.core_index,
        run_config.cladding_index,
    )
    right_input_index = np.where(
        np.abs(x - middle_separation / 2) <= right_width[0] / 2,
        run_config.core_index,
        run_config.cladding_index,
    )
    _, left_input_mode = fundamental_mode(left_input_index, run_config)
    _, right_input_mode = fundamental_mode(right_input_index, run_config)
    field = (
        right_input_mode.copy()
        if run_config.input_guide.upper() == "R"
        else left_input_mode.copy()
    ).astype(complex)

    intensity = np.zeros((x.size, z.size), dtype=float)
    matlab_left_power = np.zeros(z.size, dtype=float)
    matlab_right_power = np.zeros(z.size, dtype=float)
    intensity[:, 0] = abs(field) ** 2
    matlab_left_power[0] = 1.0
    field_at_matlab_output: np.ndarray | None = None

    field_samples: np.ndarray | None = None
    field_sample_indices: np.ndarray | None = None
    sample_lookup: dict[int, int] = {}
    if field_sample_stride is not None:
        field_sample_indices = np.unique(
            np.concatenate(
                (
                    np.arange(0, z.size, field_sample_stride, dtype=int),
                    np.asarray([z.size - 2], dtype=int),
                )
            )
        )
        field_samples = np.empty(
            (x.size, field_sample_indices.size), dtype=complex
        )
        sample_lookup = {
            int(index): position
            for position, index in enumerate(field_sample_indices)
        }
        field_samples[:, sample_lookup[0]] = field

    for z_index in range(1, z.size):
        average_index = 0.5 * (
            index[:, z_index] + index[:, z_index - 1]
        )
        field = fd_bpm_tbc_step(
            field,
            average_index,
            longitudinal_step,
            run_config,
        )
        intensity[:, z_index] = abs(field) ** 2
        matlab_left_power[z_index] = abs(
            np.trapezoid(field * left_input_index)
        ) ** 2
        matlab_right_power[z_index] = abs(
            np.trapezoid(field * right_input_index)
        ) ** 2
        if z_index == z.size - 2:
            field_at_matlab_output = field.copy()
        if z_index in sample_lookup:
            field_samples[:, sample_lookup[z_index]] = field

    output_index = z.size - 2
    left_output_index = np.where(
        np.abs(x - left_center[output_index])
        <= left_width[output_index] / 2,
        run_config.core_index,
        run_config.cladding_index,
    )
    right_output_index = np.where(
        np.abs(x - right_center[output_index])
        <= right_width[output_index] / 2,
        run_config.core_index,
        run_config.cladding_index,
    )
    left_raw, left_normalized = fundamental_mode(
        left_output_index, run_config
    )
    right_raw, right_normalized = fundamental_mode(
        right_output_index, run_config
    )
    if field_at_matlab_output is None:
        raise RuntimeError("BPM grid did not reach the MATLAB output plane")
    output_field = field_at_matlab_output

    matlab_eff_left = float(abs(np.trapezoid(output_field * left_raw)) ** 2)
    matlab_eff_right = float(abs(np.trapezoid(output_field * right_raw)) ** 2)
    normalized_eff_left = float(
        abs(np.trapezoid(np.conj(left_normalized) * output_field)) ** 2
    )
    normalized_eff_right = float(
        abs(np.trapezoid(np.conj(right_normalized) * output_field)) ** 2
    )
    final_field_norm = float(np.trapezoid(abs(output_field) ** 2))

    return SimulationResult(
        protocol=protocol,
        z=z,
        x=x,
        rabi_frequency_tau_z=omega_tau_z,
        detuning_tau_z=detuning_tau_z,
        separation=separation,
        width_difference=width_difference,
        left_width=left_width,
        right_width=right_width,
        left_center=left_center,
        right_center=right_center,
        intensity=intensity,
        matlab_left_power=matlab_left_power,
        matlab_right_power=matlab_right_power,
        ideal_target_population=exact_two_level_target(protocol),
        matlab_eff_left=matlab_eff_left,
        matlab_eff_right=matlab_eff_right,
        normalized_eff_left=normalized_eff_left,
        normalized_eff_right=normalized_eff_right,
        final_field_norm=final_field_norm,
        field_samples=field_samples,
        field_sample_indices=field_sample_indices,
    )


def short_title(protocol_id: str) -> str:
    """Return compact labels matching the supplied six-panel screenshot."""

    labels = {
        "free_joint_two_error_robust": "free: joint 2-error",
        "free_rabi_amplitude_robust_smoothed": "free: Omega-robust",
        "free_static_detuning_robust": "free: Delta-robust",
        "linear_static_detuning_robust": "linear: Delta-robust",
        "linear_rabi_amplitude_robust": "linear: Omega-robust",
        "linear_joint_error_reference": "linear: joint ref",
    }
    return labels.get(protocol_id, protocol_id.replace("_", " "))


PHYSICAL_ROBUSTNESS_STYLES = {
    "free_rabi_amplitude_robust_smoothed": ("#9467bd", "s", "-"),
    "linear_rabi_amplitude_robust": ("#ff7f0e", "s", "--"),
    "free_static_detuning_robust": ("#d62728", "^", "-"),
    "linear_static_detuning_robust": ("#1f77b4", "^", "--"),
    "free_joint_two_error_robust": ("#8c564b", "o", "-"),
    "linear_joint_error_reference": ("#2ca02c", "o", "--"),
}

PHYSICAL_ROBUSTNESS_LABELS = {
    "free_rabi_amplitude_robust_smoothed": r"Var.-Rabi: $\Omega$-robust",
    "linear_rabi_amplitude_robust": r"Fixed-Rabi: $\Omega$-robust",
    "free_static_detuning_robust": r"Var.-Rabi: $\Delta$-robust",
    "linear_static_detuning_robust": r"Fixed-Rabi: $\Delta$-robust",
    "free_joint_two_error_robust": "Var.-Rabi: joint",
    "linear_joint_error_reference": "Fixed-Rabi: joint",
}


def plot_results(
    results: list[SimulationResult],
    output_path: Path,
    mode_name: str,
    config: SimulationConfig,
) -> None:
    """Create controls, geometry, and BPM intensity panels for all protocols."""

    figure, axes = plt.subplots(
        3,
        len(results),
        figsize=(18, 8),
        constrained_layout=True,
    )
    figure.suptitle(
        f"Python reproduction of MATLAB mapping ({mode_name}), "
        f"Z = {config.device_length * 1e3:g} mm, input {config.input_guide}",
        fontsize=14,
    )

    for column, result in enumerate(results):
        tau = result.z / config.device_length
        control_axis = axes[0, column]
        control_axis.plot(tau, result.rabi_frequency_tau_z, color="blue", lw=1.3)
        control_axis.plot(tau, result.detuning_tau_z, color="red", lw=1.3)
        control_axis.axhline(0.0, color="0.6", ls=":", lw=0.8)
        control_axis.set_title(short_title(result.protocol.protocol_id), fontsize=10)
        control_axis.grid(alpha=0.3)
        if column == 0:
            control_axis.set_ylabel("control per tau")
            control_axis.legend(["Omega", "Delta"], loc="lower center", ncol=2)

        geometry_axis = axes[1, column]
        geometry_axis.plot(
            tau,
            result.separation * 1e6,
            color="blue",
            lw=1.3,
        )
        geometry_axis.set_ylabel("D (um)" if column == 0 else "")
        geometry_axis.grid(alpha=0.3)
        width_axis = geometry_axis.twinx()
        width_axis.plot(
            tau,
            result.width_difference * 1e6,
            color="red",
            lw=1.3,
        )
        if column == len(results) - 1:
            width_axis.set_ylabel("delta wc (um)", color="red")
        width_axis.tick_params(axis="y", colors="red", labelsize=8)

        field_axis = axes[2, column]
        field_axis.pcolormesh(
            result.z * 1e6,
            result.x * 1e6,
            result.intensity,
            shading="auto",
            cmap="jet",
        )
        field_axis.plot(
            result.z * 1e6,
            (result.left_center + result.left_width / 2) * 1e6,
            color="white",
            lw=1.0,
        )
        field_axis.plot(
            result.z * 1e6,
            (result.left_center - result.left_width / 2) * 1e6,
            color="white",
            lw=1.0,
        )
        field_axis.plot(
            result.z * 1e6,
            (result.right_center + result.right_width / 2) * 1e6,
            color="white",
            lw=1.0,
        )
        field_axis.plot(
            result.z * 1e6,
            (result.right_center - result.right_width / 2) * 1e6,
            color="white",
            lw=1.0,
        )
        field_axis.set_ylim(-10.0, 10.0)
        field_axis.set_xlabel("z (um)")
        if column == 0:
            field_axis.set_ylabel("x (um)")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def plot_coupled_mode_diagnostics(
    results: list[SimulationResult],
    diagnostics: list[CoupledModeDiagnostic],
    output_path: Path,
    mode_name: str,
) -> None:
    """Plot requested controls against parameters extracted from local modes."""

    figure, axes = plt.subplots(
        2,
        len(results),
        figsize=(18, 6),
        constrained_layout=True,
    )
    figure.suptitle(
        f"Local coupled-mode audit of empirical geometry ({mode_name})",
        fontsize=14,
    )
    for column, (result, diagnostic) in enumerate(zip(results, diagnostics, strict=True)):
        coupling_axis = axes[0, column]
        coupling_axis.plot(
            diagnostic.tau,
            diagnostic.requested_coupling,
            color="blue",
            lw=1.2,
            label="requested",
        )
        coupling_axis.plot(
            diagnostic.tau,
            diagnostic.extracted_coupling,
            color="black",
            marker="o",
            ms=2.5,
            lw=0.8,
            label="extracted",
        )
        coupling_axis.set_title(short_title(result.protocol.protocol_id), fontsize=10)
        coupling_axis.grid(alpha=0.3)
        if column == 0:
            coupling_axis.set_ylabel("coupling (1/m)")
            coupling_axis.legend(fontsize=8)

        detuning_axis = axes[1, column]
        detuning_axis.plot(
            diagnostic.tau,
            diagnostic.requested_detuning,
            color="red",
            lw=1.2,
            label="requested",
        )
        detuning_axis.plot(
            diagnostic.tau,
            diagnostic.extracted_detuning,
            color="black",
            marker="o",
            ms=2.5,
            lw=0.8,
            label="extracted",
        )
        detuning_axis.axhline(0.0, color="0.6", ls=":", lw=0.8)
        detuning_axis.set_xlabel("tau")
        detuning_axis.grid(alpha=0.3)
        if column == 0:
            detuning_axis.set_ylabel("detuning (1/m)")
            detuning_axis.legend(fontsize=8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def write_metrics(
    results: list[SimulationResult],
    diagnostics: list[CoupledModeDiagnostic],
    output_path: Path,
    mode_name: str,
) -> None:
    """Write geometry and endpoint diagnostics without overwriting raw data."""

    fieldnames = [
        "protocol_id",
        "mapping_mode",
        "control_intervals",
        "bpm_z_points",
        "ideal_target_population",
        "separation_min_um",
        "separation_max_um",
        "left_width_min_um",
        "left_width_max_um",
        "right_width_min_um",
        "right_width_max_um",
        "matlab_eff_left",
        "matlab_eff_right",
        "normalized_eff_left",
        "normalized_eff_right",
        "final_field_norm",
        "local_cmt_samples",
        "coupling_relative_rmse",
        "detuning_relative_rmse",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result, diagnostic in zip(results, diagnostics, strict=True):
            coupling_scale = max(
                float(np.max(abs(diagnostic.requested_coupling))),
                np.finfo(float).eps,
            )
            detuning_scale = max(
                float(np.max(abs(diagnostic.requested_detuning))),
                np.finfo(float).eps,
            )
            coupling_relative_rmse = float(
                np.sqrt(
                    np.mean(
                        (
                            diagnostic.extracted_coupling
                            - diagnostic.requested_coupling
                        )
                        ** 2
                    )
                )
                / coupling_scale
            )
            detuning_relative_rmse = float(
                np.sqrt(
                    np.mean(
                        (
                            diagnostic.extracted_detuning
                            - diagnostic.requested_detuning
                        )
                        ** 2
                    )
                )
                / detuning_scale
            )
            writer.writerow(
                {
                    "protocol_id": result.protocol.protocol_id,
                    "mapping_mode": mode_name,
                    "control_intervals": len(result.protocol.tau_midpoint),
                    "bpm_z_points": len(result.z),
                    "ideal_target_population": result.ideal_target_population,
                    "separation_min_um": result.separation.min() * 1e6,
                    "separation_max_um": result.separation.max() * 1e6,
                    "left_width_min_um": result.left_width.min() * 1e6,
                    "left_width_max_um": result.left_width.max() * 1e6,
                    "right_width_min_um": result.right_width.min() * 1e6,
                    "right_width_max_um": result.right_width.max() * 1e6,
                    "matlab_eff_left": result.matlab_eff_left,
                    "matlab_eff_right": result.matlab_eff_right,
                    "normalized_eff_left": result.normalized_eff_left,
                    "normalized_eff_right": result.normalized_eff_right,
                    "final_field_norm": result.final_field_norm,
                    "local_cmt_samples": len(diagnostic.tau),
                    "coupling_relative_rmse": coupling_relative_rmse,
                    "detuning_relative_rmse": detuning_relative_rmse,
                }
            )


def physical_sweeps() -> list[PhysicalSweep]:
    """Return Tseng-style physical device perturbations.

    The spacing, index-contrast, and wavelength scans follow the processes
    used in Figs. 5, 6, and 9 of Tseng *et al.* (OE 22, 18849, 2014).  The
    wavelength sweep deliberately keeps refractive indices fixed, matching
    that paper's no-material-dispersion approximation.  Wavelength and device
    length are sampled symmetrically around their nominal values.  The
    supplied geometry fits are calibrated at 1.55 um, so this remains
    exploratory.
    """

    return [
        PhysicalSweep(
            "spacing_offset_um",
            r"Waveguide spacing error, $\delta D$ ($\mu$m)",
            np.linspace(-1.0, 1.0, 21),
        ),
        PhysicalSweep(
            "core_cladding_contrast_change_percent",
            r"Index-contrast variation, $\delta(\Delta n)/\Delta n_0$ (%)",
            np.linspace(-75.0, 75.0, 21),
        ),
        PhysicalSweep(
            "wavelength_um",
            r"Wavelength error, $\Delta\lambda/\lambda_0$",
            np.round(np.linspace(1.10, 2.00, 21), 6),
        ),
        PhysicalSweep(
            "longitudinal_scale",
            r"Device-length error, $\Delta L/L_0$",
            np.round(np.linspace(0.25, 1.75, 21), 6),
        ),
    ]


def tseng_channel_protocol_ids() -> dict[str, tuple[str, ...]]:
    """Return protocols relevant to each Tseng-style dominant error channel.

    Length, spacing, and index-contrast scans follow the paper's Omega-coupler
    comparison, whereas wavelength follows its Delta-coupler comparison.  The
    joint-error candidate and reference remain in every panel.
    """

    rabi_related = (
        "free_rabi_amplitude_robust_smoothed",
        "linear_rabi_amplitude_robust",
        "free_joint_two_error_robust",
        "linear_joint_error_reference",
    )
    detuning_related = (
        "free_static_detuning_robust",
        "linear_static_detuning_robust",
        "free_joint_two_error_robust",
        "linear_joint_error_reference",
    )
    return {
        "spacing_offset_um": rabi_related,
        "core_cladding_contrast_change_percent": rabi_related,
        "wavelength_um": detuning_related,
        "longitudinal_scale": rabi_related,
    }


def tseng_dominant_error_channel(sweep_id: str) -> str:
    """Name the paper's leading two-level error channel for one sweep."""

    if sweep_id == "wavelength_um":
        return "static_detuning"
    if sweep_id in {
        "spacing_offset_um",
        "core_cladding_contrast_change_percent",
        "longitudinal_scale",
    }:
        return "rabi_amplitude"
    raise ValueError(f"Unknown physical sweep: {sweep_id}")


def perturbation_configuration(
    config: SimulationConfig,
    sweep_id: str,
    value: float,
) -> tuple[SimulationConfig, float, float]:
    """Convert a sweep coordinate into BPM configuration and geometry shifts.

    Returns ``(config, spacing_offset_m, longitudinal_scale)``.  The geometry
    calibration itself remains anchored to the baseline 1.55-um, 2-mm design.
    """

    if sweep_id == "spacing_offset_um":
        return config, value * 1e-6, 1.0
    if sweep_id == "core_cladding_contrast_change_percent":
        baseline_contrast = config.core_index - config.cladding_index
        perturbed_core_index = config.cladding_index + baseline_contrast * (
            1.0 + value / 100.0
        )
        return replace(config, core_index=perturbed_core_index), 0.0, 1.0
    if sweep_id == "wavelength_um":
        return replace(config, wavelength=value * 1e-6), 0.0, 1.0
    if sweep_id == "longitudinal_scale":
        return config, 0.0, value
    raise ValueError(f"Unknown physical sweep: {sweep_id}")


def run_physical_robustness(
    protocols: list[Protocol],
    config: SimulationConfig,
    convention_scale: float,
    protocol_ids_by_sweep: dict[str, tuple[str, ...]] | None = None,
) -> list[RobustnessRecord]:
    """Evaluate target-port fidelity under physical waveguide perturbations.

    When ``protocol_ids_by_sweep`` is supplied, only the listed protocols are
    evaluated for each sweep, in the listed order.
    """

    records: list[RobustnessRecord] = []
    protocol_by_id = {protocol.protocol_id: protocol for protocol in protocols}
    for sweep in physical_sweeps():
        print(f"Physical sweep: {sweep.identifier}", flush=True)
        if protocol_ids_by_sweep is None:
            selected_protocols = protocols
        else:
            selected_ids = protocol_ids_by_sweep[sweep.identifier]
            missing_ids = [
                protocol_id
                for protocol_id in selected_ids
                if protocol_id not in protocol_by_id
            ]
            if missing_ids:
                raise ValueError(
                    f"Missing protocols for {sweep.identifier}: {missing_ids}"
                )
            selected_protocols = [
                protocol_by_id[protocol_id] for protocol_id in selected_ids
            ]
        for protocol in selected_protocols:
            print(f"  {short_title(protocol.protocol_id)}", flush=True)
            for value in sweep.values:
                sweep_config, spacing_offset, longitudinal_scale = (
                    perturbation_configuration(config, sweep.identifier, value)
                )
                result = simulate_protocol(
                    protocol,
                    sweep_config,
                    convention_scale,
                    spacing_offset=spacing_offset,
                    longitudinal_scale=longitudinal_scale,
                )
                records.append(
                    RobustnessRecord(
                        sweep_id=sweep.identifier,
                        protocol_id=protocol.protocol_id,
                        value=float(value),
                        target_fidelity=result.normalized_eff_right,
                        final_field_norm=result.final_field_norm,
                    )
                )
    return records


def plot_physical_robustness(
    records: list[RobustnessRecord],
    output_path: Path,
) -> None:
    """Plot physical-parameter scans without explanatory panel titles."""

    sweeps = physical_sweeps()
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    reference_values = {
        "spacing_offset_um": 0.0,
        "core_cladding_contrast_change_percent": 0.0,
        "wavelength_um": 1.55,
        "longitudinal_scale": 1.0,
    }

    def plot_coordinate(sweep_id: str, value: float) -> float:
        """Use relative errors for scans whose nominal value is nonzero."""

        reference = reference_values[sweep_id]
        if sweep_id in {"wavelength_um", "longitudinal_scale"}:
            return (value - reference) / reference
        return value

    legend_locations = {
        "spacing_offset_um": "lower left",
        "core_cladding_contrast_change_percent": "lower right",
        "wavelength_um": "lower right",
        "longitudinal_scale": "lower left",
    }
    for axis, sweep in zip(axes.flat, sweeps, strict=True):
        protocol_ids = list(
            dict.fromkeys(
                record.protocol_id
                for record in records
                if record.sweep_id == sweep.identifier
            )
        )
        for protocol_id in protocol_ids:
            subset = [
                record
                for record in records
                if record.sweep_id == sweep.identifier
                and record.protocol_id == protocol_id
            ]
            subset.sort(key=lambda record: record.value)
            color, marker, line_style = PHYSICAL_ROBUSTNESS_STYLES[
                protocol_id
            ]
            axis.plot(
                [
                    plot_coordinate(record.sweep_id, record.value)
                    for record in subset
                ],
                [record.target_fidelity for record in subset],
                marker=marker,
                ms=3.5,
                lw=1.2,
                ls=line_style,
                color=color,
                label=PHYSICAL_ROBUSTNESS_LABELS[protocol_id],
            )
        axis.axhline(0.95, color="0.45", ls=":", lw=1.0)
        axis.axvline(0.0, color="0.6", ls=":", lw=1.0)
        axis.set_xlabel(sweep.axis_label)
        axis.set_ylabel(r"Target-mode efficiency, $\eta$")
        axis.set_ylim(0.0, 1.03)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=7.5, loc=legend_locations[sweep.identifier])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def write_physical_robustness(
    records: list[RobustnessRecord],
    config: SimulationConfig,
    output_path: Path,
    protocol_selection: str = "all_protocols",
) -> None:
    """Preserve raw sweep values and baseline BPM settings in a CSV file."""

    fieldnames = [
        "sweep_id",
        "protocol_id",
        "parameter_value",
        "target_fidelity_right_mode",
        "final_field_norm",
        "baseline_device_length_mm",
        "baseline_wavelength_um",
        "baseline_core_index",
        "baseline_cladding_index",
        "mapping_convention",
        "dominant_error_channel",
        "protocol_selection",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "sweep_id": record.sweep_id,
                    "protocol_id": record.protocol_id,
                    "parameter_value": record.value,
                    "target_fidelity_right_mode": record.target_fidelity,
                    "final_field_norm": record.final_field_norm,
                    "baseline_device_length_mm": config.device_length * 1e3,
                    "baseline_wavelength_um": config.wavelength * 1e6,
                    "baseline_core_index": config.core_index,
                    "baseline_cladding_index": config.cladding_index,
                    "mapping_convention": "Omega/(2Z), Delta/(2Z)",
                    "dominant_error_channel": (
                        tseng_dominant_error_channel(record.sweep_id)
                    ),
                    "protocol_selection": protocol_selection,
                }
            )


def spacing_offset_for_rabi_error(
    fractional_rabi_error: float,
    config: SimulationConfig,
) -> float:
    """Map ``Omega -> (1+epsilon) Omega`` to a uniform spacing shift.

    The empirical coupling law is ``kappa(D) = kappa0 exp[-gamma(D-D0)]``.
    Therefore ``delta_D = -log(1+epsilon)/gamma`` in um.  The returned value
    is in m and requires ``epsilon > -1``.
    """

    if fractional_rabi_error <= -1.0:
        raise ValueError("fractional Rabi error must be greater than -1")
    spacing_offset_um = -np.log1p(fractional_rabi_error) / (
        config.coupling_decay_per_um
    )
    return float(spacing_offset_um * 1e-6)


def width_offset_for_detuning_error(
    detuning_offset_over_pi: float,
    config: SimulationConfig,
) -> float:
    """Map an additive normalized detuning error to differential width.

    With the matched Hamiltonian convention, a differential half-width shift
    ``delta_w`` changes the full normalized detuning by
    ``delta_Delta = 2 Z detuning_per_width_m delta_w``.  The returned shift is
    in m and is added to the left width and subtracted from the right width.
    """

    normalized_detuning_offset = detuning_offset_over_pi * np.pi
    return float(
        normalized_detuning_offset
        / (2.0 * config.device_length * config.detuning_per_width_m)
    )


def run_channel_matched_robustness(
    protocols: list[Protocol],
    config: SimulationConfig,
    convention_scale: float,
) -> list[ChannelMatchedRecord]:
    """Run only the physical perturbations matched to each control objective."""

    by_id = {protocol.protocol_id: protocol for protocol in protocols}
    rabi_protocol_ids = [
        "free_rabi_amplitude_robust_smoothed",
        "linear_rabi_amplitude_robust",
    ]
    detuning_protocol_ids = [
        "free_static_detuning_robust",
        "linear_static_detuning_robust",
    ]
    joint_protocol_ids = [
        "free_joint_two_error_robust",
        "linear_joint_error_reference",
    ]
    rabi_errors = np.linspace(-0.5, 0.5, 21)
    detuning_offsets = np.linspace(-1.5, 1.5, 31)
    joint_rabi_errors = np.linspace(-0.5, 0.5, 9)
    joint_detuning_offsets = np.linspace(-1.0, 1.0, 9)
    records: list[ChannelMatchedRecord] = []

    def append_result(
        test_family: str,
        protocol_id: str,
        fractional_rabi_error: float,
        detuning_offset_over_pi: float,
    ) -> None:
        spacing_offset = spacing_offset_for_rabi_error(
            fractional_rabi_error, config
        )
        width_offset = width_offset_for_detuning_error(
            detuning_offset_over_pi, config
        )
        result = simulate_protocol(
            by_id[protocol_id],
            config,
            convention_scale,
            spacing_offset=spacing_offset,
            differential_width_offset=width_offset,
        )
        records.append(
            ChannelMatchedRecord(
                test_family=test_family,
                protocol_id=protocol_id,
                fractional_rabi_error=float(fractional_rabi_error),
                detuning_offset_over_pi=float(detuning_offset_over_pi),
                spacing_offset_um=spacing_offset * 1e6,
                differential_width_offset_nm=width_offset * 1e9,
                target_fidelity=result.normalized_eff_right,
                final_field_norm=result.final_field_norm,
            )
        )

    print("Matched Rabi-error test: spacing perturbation", flush=True)
    for protocol_id in rabi_protocol_ids:
        print(f"  {short_title(protocol_id)}", flush=True)
        for rabi_error in rabi_errors:
            append_result("rabi", protocol_id, rabi_error, 0.0)

    print("Matched detuning-error test: differential-width perturbation", flush=True)
    for protocol_id in detuning_protocol_ids:
        print(f"  {short_title(protocol_id)}", flush=True)
        for detuning_offset in detuning_offsets:
            append_result("detuning", protocol_id, 0.0, detuning_offset)

    print("Matched joint-error test: spacing x differential width", flush=True)
    for protocol_id in joint_protocol_ids:
        print(f"  {short_title(protocol_id)}", flush=True)
        for detuning_offset in joint_detuning_offsets:
            for rabi_error in joint_rabi_errors:
                append_result(
                    "joint",
                    protocol_id,
                    rabi_error,
                    detuning_offset,
                )
    return records


def plot_channel_matched_robustness(
    records: list[ChannelMatchedRecord],
    output_path: Path,
    config: SimulationConfig,
) -> None:
    """Plot objective-matched 1D scans and the two joint-error maps."""

    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    figure.suptitle(
        "BPM robustness with control errors mapped to waveguide geometry",
        fontsize=14,
    )

    rabi_axis = axes[0, 0]
    rabi_records = [record for record in records if record.test_family == "rabi"]
    for protocol_id in dict.fromkeys(record.protocol_id for record in rabi_records):
        subset = sorted(
            (record for record in rabi_records if record.protocol_id == protocol_id),
            key=lambda record: record.fractional_rabi_error,
        )
        rabi_axis.plot(
            [record.fractional_rabi_error for record in subset],
            [record.target_fidelity for record in subset],
            marker="o",
            ms=3,
            lw=1.3,
            label=short_title(protocol_id),
        )
    rabi_axis.set_xlabel("fractional Rabi error εΩ")
    rabi_axis.set_ylabel("right-port mode fidelity")
    rabi_axis.set_title("Rabi robustness: uniform spacing shift")
    rabi_axis.set_xlim(-0.5, 0.5)
    rabi_axis.set_ylim(0.0, 1.03)
    rabi_axis.axhline(0.95, color="0.45", ls=":", lw=1.0)
    rabi_axis.axvline(0.0, color="0.6", ls=":", lw=1.0)
    rabi_axis.grid(alpha=0.3)
    rabi_axis.legend(fontsize=8)
    rabi_top_axis = rabi_axis.secondary_xaxis(
        "top",
        functions=(
            lambda error: -np.log1p(error) / config.coupling_decay_per_um,
            lambda shift_um: np.exp(
                -config.coupling_decay_per_um * shift_um
            )
            - 1.0,
        ),
    )
    rabi_top_axis.set_xlabel("equivalent spacing shift δD (um)")

    detuning_axis = axes[0, 1]
    detuning_records = [
        record for record in records if record.test_family == "detuning"
    ]
    for protocol_id in dict.fromkeys(
        record.protocol_id for record in detuning_records
    ):
        subset = sorted(
            (
                record
                for record in detuning_records
                if record.protocol_id == protocol_id
            ),
            key=lambda record: record.detuning_offset_over_pi,
        )
        detuning_axis.plot(
            [record.detuning_offset_over_pi for record in subset],
            [record.target_fidelity for record in subset],
            marker="o",
            ms=3,
            lw=1.3,
            label=short_title(protocol_id),
        )
    detuning_axis.set_xlabel("additive detuning offset δΔ / pi")
    detuning_axis.set_ylabel("right-port mode fidelity")
    detuning_axis.set_title("Detuning robustness: differential width shift")
    detuning_axis.set_ylim(0.0, 1.03)
    detuning_axis.axhline(0.95, color="0.45", ls=":", lw=1.0)
    detuning_axis.axvline(0.0, color="0.6", ls=":", lw=1.0)
    detuning_axis.grid(alpha=0.3)
    detuning_axis.legend(fontsize=8)
    detuning_width_scale_nm = (
        np.pi
        / (2.0 * config.device_length * config.detuning_per_width_m)
        * 1e9
    )
    detuning_top_axis = detuning_axis.secondary_xaxis(
        "top",
        functions=(
            lambda error_over_pi: error_over_pi * detuning_width_scale_nm,
            lambda shift_nm: shift_nm / detuning_width_scale_nm,
        ),
    )
    detuning_top_axis.set_xlabel("equivalent differential half-width shift (nm)")

    joint_protocol_ids = [
        "free_joint_two_error_robust",
        "linear_joint_error_reference",
    ]
    image = None
    for axis, protocol_id in zip(axes[1], joint_protocol_ids, strict=True):
        subset = [
            record
            for record in records
            if record.test_family == "joint" and record.protocol_id == protocol_id
        ]
        rabi_values = sorted(
            {record.fractional_rabi_error for record in subset}
        )
        detuning_values = sorted(
            {record.detuning_offset_over_pi for record in subset}
        )
        fidelity = np.empty((len(detuning_values), len(rabi_values)))
        lookup = {
            (record.detuning_offset_over_pi, record.fractional_rabi_error): (
                record.target_fidelity
            )
            for record in subset
        }
        for row, detuning_value in enumerate(detuning_values):
            for column, rabi_value in enumerate(rabi_values):
                fidelity[row, column] = lookup[(detuning_value, rabi_value)]
        image = axis.imshow(
            fidelity,
            origin="lower",
            aspect="auto",
            extent=(
                min(rabi_values),
                max(rabi_values),
                min(detuning_values),
                max(detuning_values),
            ),
            vmin=0.0,
            vmax=1.0,
            cmap="viridis",
        )
        axis.contour(
            rabi_values,
            detuning_values,
            fidelity,
            levels=[0.95],
            colors="white",
            linewidths=1.2,
        )
        axis.plot(0.0, 0.0, marker="+", color="red", ms=9, mew=1.5)
        axis.set_xlabel("fractional Rabi error εΩ")
        axis.set_ylabel("additive detuning offset δΔ / pi")
        axis.set_title(f"Joint test: {short_title(protocol_id)}")
    if image is not None:
        figure.colorbar(
            image,
            ax=list(axes[1]),
            label="right-port mode fidelity",
            shrink=0.88,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def write_channel_matched_robustness(
    records: list[ChannelMatchedRecord],
    output_path: Path,
) -> None:
    """Write control errors, equivalent geometry errors, and BPM observables."""

    fieldnames = [
        "test_family",
        "protocol_id",
        "fractional_rabi_error",
        "additive_detuning_offset_over_pi",
        "equivalent_spacing_offset_um",
        "equivalent_differential_half_width_offset_nm",
        "target_fidelity_right_mode",
        "final_field_norm",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "test_family": record.test_family,
                    "protocol_id": record.protocol_id,
                    "fractional_rabi_error": record.fractional_rabi_error,
                    "additive_detuning_offset_over_pi": (
                        record.detuning_offset_over_pi
                    ),
                    "equivalent_spacing_offset_um": record.spacing_offset_um,
                    "equivalent_differential_half_width_offset_nm": (
                        record.differential_width_offset_nm
                    ),
                    "target_fidelity_right_mode": record.target_fidelity,
                    "final_field_norm": record.final_field_norm,
                }
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument(
        "--mode",
        choices=("matlab", "matched"),
        default="matlab",
        help="MATLAB as written, or candidate factor-1/2 convention match",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("python_bpm_validation"),
    )
    parser.add_argument(
        "--physical-robustness",
        action="store_true",
        help="scan physical waveguide parameters with the matched convention",
    )
    parser.add_argument(
        "--channel-matched-robustness",
        action="store_true",
        help="map each optimized error channel to its waveguide perturbation",
    )
    parser.add_argument(
        "--tseng-channel-robustness",
        action="store_true",
        help="plot four protocols selected by the Tseng dominant channel",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = SimulationConfig()
    convention_scale = 1.0 if args.mode == "matlab" else 0.5
    protocols = load_protocols(args.csv)

    robustness_run_count = sum(
        (
            args.physical_robustness,
            args.channel_matched_robustness,
            args.tseng_channel_robustness,
        )
    )
    if robustness_run_count > 1:
        raise ValueError("choose only one robustness run")

    if args.tseng_channel_robustness:
        if args.mode != "matched":
            raise ValueError(
                "Tseng-channel robustness must use --mode matched"
            )
        robustness_output_dir = (
            args.output_dir
            / "physical_parameter_robustness_pinn_21pt_symmetric"
        )
        records = run_physical_robustness(
            protocols,
            config,
            convention_scale,
            protocol_ids_by_sweep=tseng_channel_protocol_ids(),
        )
        figure_path = (
            robustness_output_dir
            / "physical_parameter_robustness_pinn_21pt_symmetric.png"
        )
        csv_path = (
            robustness_output_dir
            / "physical_parameter_robustness_pinn_21pt_symmetric.csv"
        )
        plot_physical_robustness(records, figure_path)
        write_physical_robustness(
            records,
            config,
            csv_path,
            protocol_selection="tseng_dominant_channel_plus_joint",
        )
        print(f"Wrote {figure_path}")
        print(f"Wrote {csv_path}")
        return

    if args.channel_matched_robustness:
        if args.mode != "matched":
            raise ValueError(
                "channel-matched robustness must use --mode matched"
            )
        matched_output_dir = args.output_dir / "channel_matched_robustness"
        records = run_channel_matched_robustness(
            protocols,
            config,
            convention_scale,
        )
        figure_path = matched_output_dir / "channel_matched_robustness.png"
        csv_path = matched_output_dir / "channel_matched_robustness.csv"
        plot_channel_matched_robustness(records, figure_path, config)
        write_channel_matched_robustness(records, csv_path)
        print(f"Wrote {figure_path}")
        print(f"Wrote {csv_path}")
        return

    if args.physical_robustness:
        if args.mode != "matched":
            raise ValueError(
                "physical robustness must use --mode matched to preserve the "
                "Hamiltonian convention"
            )
        robustness_output_dir = args.output_dir / "physical_robustness_matched"
        records = run_physical_robustness(
            protocols,
            config,
            convention_scale,
        )
        figure_path = robustness_output_dir / "physical_robustness.png"
        csv_path = robustness_output_dir / "physical_robustness.csv"
        plot_physical_robustness(records, figure_path)
        write_physical_robustness(records, config, csv_path)
        print(f"Wrote {figure_path}")
        print(f"Wrote {csv_path}")
        return

    results: list[SimulationResult] = []
    for protocol in protocols:
        print(f"Running {protocol.protocol_id} ({args.mode})...", flush=True)
        result = simulate_protocol(protocol, config, convention_scale)
        results.append(result)
        print(
            f"  ideal target={result.ideal_target_population:.9f}, "
            f"D={result.separation.min() * 1e6:.3f}-"
            f"{result.separation.max() * 1e6:.3f} um, "
            f"normalized output L/R={result.normalized_eff_left:.6f}/"
            f"{result.normalized_eff_right:.6f}",
            flush=True,
        )

    diagnostics = [
        extract_local_coupled_mode_parameters(
            result,
            config,
            convention_scale,
        )
        for result in results
    ]
    figure_path = args.output_dir / f"python_{args.mode}_six_protocols.png"
    cmt_figure_path = args.output_dir / f"python_{args.mode}_local_cmt.png"
    metrics_path = args.output_dir / f"python_{args.mode}_metrics.csv"
    plot_results(results, figure_path, args.mode, config)
    plot_coupled_mode_diagnostics(
        results,
        diagnostics,
        cmt_figure_path,
        args.mode,
    )
    write_metrics(results, diagnostics, metrics_path, args.mode)
    print(f"Wrote {figure_path}")
    print(f"Wrote {cmt_figure_path}")
    print(f"Wrote {metrics_path}")


if __name__ == "__main__":
    main()
