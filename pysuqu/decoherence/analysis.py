"""Bounded analysis helpers for the decoherence refactor."""

from __future__ import annotations

import warnings

import numpy as np

from .electronics import Sii_D2S, Sii2T_Double, T2Sii_Double
from .results import BiasCurrentVoltageResult, T1Result, XYCurrentVoltageResult
from ..funclib.noisemodel import temp2nbar
from ..qubit.base import Phi0
from ..qubit.circuit import estimate_drive_line_t1_ns

EULER_GAMMA = 0.577216


def estimate_coupler_limited_qubit_t1(
    *,
    coupler_t1_s: float,
    coupler_participation: float,
    coupler_count: int = 1,
) -> T1Result:
    """Estimate a qubit T1 limit from independent, identical couplers.

    ``coupler_participation`` is the dressed-qubit energy participation of one
    coupler. Independent decay rates add as
    ``gamma_total = coupler_count * coupler_participation / coupler_t1_s``.
    """
    try:
        coupler_t1_s = float(coupler_t1_s)
        coupler_participation = float(coupler_participation)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            'coupler_t1_s and coupler_participation must be numeric.'
        ) from exc

    if not np.isfinite(coupler_t1_s) or coupler_t1_s <= 0:
        raise ValueError('coupler_t1_s must be a finite positive number.')
    if not np.isfinite(coupler_participation) or not 0 <= coupler_participation <= 1:
        raise ValueError('coupler_participation must be finite and within [0, 1].')
    if isinstance(coupler_count, (bool, np.bool_)) or not isinstance(
        coupler_count,
        (int, np.integer),
    ):
        raise ValueError('coupler_count must be a positive integer.')

    coupler_count = int(coupler_count)
    if coupler_count <= 0:
        raise ValueError('coupler_count must be a positive integer.')

    gamma_single_s_inv = coupler_participation / coupler_t1_s
    gamma_total_s_inv = coupler_count * gamma_single_s_inv
    qubit_t1_s = np.inf if gamma_total_s_inv == 0 else 1 / gamma_total_s_inv

    return T1Result(
        value=qubit_t1_s,
        metadata={
            'source': 'coupler_loss',
            'assumption': 'independent_identical_couplers',
            'coupler_t1_s': coupler_t1_s,
            'coupler_participation': coupler_participation,
            'coupler_count': coupler_count,
        },
        fit_diagnostics={
            'gamma_single_s_inv': gamma_single_s_inv,
            'gamma_total_s_inv': gamma_total_s_inv,
        },
    )


def estimate_coupler_limited_qubit_t1_combined(
    *,
    t1_gate_s: float,
    t1_off_s: float,
    couplers_per_qubit: int,
) -> T1Result:
    """Combine gate/off coupler T1 limits by adding independent rates.

    One coupler is assumed to be at the gate operating point and the remaining
    ``couplers_per_qubit - 1`` couplers are at the coupling-off operating point.
    Infinite single-coupler T1 values contribute zero rate.
    """
    try:
        t1_gate_s = float(t1_gate_s)
        t1_off_s = float(t1_off_s)
    except (TypeError, ValueError) as exc:
        raise ValueError('t1_gate_s and t1_off_s must be numeric.') from exc

    for label, value in (('t1_gate_s', t1_gate_s), ('t1_off_s', t1_off_s)):
        if np.isnan(value) or value <= 0 or (np.isinf(value) and value < 0):
            raise ValueError(f'{label} must be a positive number.')

    if isinstance(couplers_per_qubit, (bool, np.bool_)) or not isinstance(
        couplers_per_qubit,
        (int, np.integer),
    ):
        raise ValueError('couplers_per_qubit must be a positive integer.')

    couplers_per_qubit = int(couplers_per_qubit)
    if couplers_per_qubit <= 0:
        raise ValueError('couplers_per_qubit must be a positive integer.')

    gamma_gate_s_inv = 1 / t1_gate_s
    gamma_off_s_inv = 1 / t1_off_s
    gamma_total_s_inv = gamma_gate_s_inv + (
        couplers_per_qubit - 1
    ) * gamma_off_s_inv
    qubit_t1_s = np.inf if gamma_total_s_inv == 0 else 1 / gamma_total_s_inv

    return T1Result(
        value=qubit_t1_s,
        metadata={
            'source': 'coupler_loss',
            'assumption': 'one_gate_and_remaining_off_couplers',
            'couplers_per_qubit': couplers_per_qubit,
            'gate_coupler_count': 1,
            'off_coupler_count': couplers_per_qubit - 1,
            't1_gate_s': t1_gate_s,
            't1_off_s': t1_off_s,
        },
        fit_diagnostics={
            'gamma_gate_s_inv': gamma_gate_s_inv,
            'gamma_off_s_inv': gamma_off_s_inv,
            'gamma_total_s_inv': gamma_total_s_inv,
            'rate_gate_s_inv': gamma_gate_s_inv,
            'rate_off_s_inv': gamma_off_s_inv,
            'rate_total_s_inv': gamma_total_s_inv,
            't1_gate_s': t1_gate_s,
            't1_off_s': t1_off_s,
            't1_total_s': qubit_t1_s,
            'qubit_t1_s': qubit_t1_s,
        },
    )


class ZDephasingAnalyzer:
    """Core Z-side dephasing analysis used behind the facade."""

    def __init__(self, *, couple_term: float):
        self.couple_term = couple_term

    def calculate_tphi1(self, *, noise_output, sensitivity: float) -> float:
        sw = Sii_D2S(noise_output.white_noise, noise_output.white_ref_freq) * (
            2 * sensitivity * self.couple_term
        ) ** 2
        return 4 / sw if sw > 0 else np.inf

    def calculate_bias_current_voltage(
        self,
        *,
        phi_fraction: float,
        attenuation_setup: np.ndarray,
    ) -> BiasCurrentVoltageResult:
        phi_bias = phi_fraction * Phi0

        chip_current_A = phi_bias / self.couple_term / 2
        chip_current_uA = chip_current_A * 1e6
        chip_voltage_mV = chip_current_uA * 50 / 1000

        total_attenuation_dB = np.sum(attenuation_setup)

        chip_current_mA = chip_current_A * 1e3
        room_current_mA = chip_current_mA * 10 ** (total_attenuation_dB / 20)
        room_voltage_mV = room_current_mA * 50

        room_power_W = room_current_mA**2 * 50 / 2 / 1e3
        room_power_dBm = 10 * np.log10(room_power_W)

        return {
            'phi_bias': phi_bias,
            'chip_current_uA': chip_current_uA,
            'chip_voltage_mV': chip_voltage_mV,
            'total_attenuation_dB': total_attenuation_dB,
            'room_current_mA': room_current_mA,
            'room_voltage_mV': room_voltage_mV,
            'room_power_dBm': room_power_dBm,
        }

    def calculate_tphi2_cal(
        self,
        *,
        noise_output,
        sensitivity_factor: float,
        experiment: str,
        delay_list: np.ndarray,
    ) -> float:
        if noise_output.fit_result is None:
            raise ValueError("Analytical 'cal' method requires fitted 1/f noise diagnostics.")

        noise_1fcoef = noise_output.fit_result.fit_diagnostics['1f_coef']
        noise_f = noise_1fcoef * (sensitivity_factor * 2) ** 2

        if experiment == 'SpinEcho':
            return np.sqrt(1 / (np.log(2) * noise_f))

        if experiment == 'Ramsey':
            freq_c = np.min(noise_output.frequency)
            mean_delay = np.mean(delay_list)
            coef = (0.75 + EULER_GAMMA + np.log(2 * np.pi * freq_c * mean_delay)) / np.pi
            return np.sqrt(1 / (coef * noise_f))

        raise ValueError(f"Experiment {experiment} not supported for analytical calc.")


class XYRelaxationAnalyzer:
    """Core XY-side relaxation analysis used behind the facade."""

    def __init__(self, *, couple_term: float):
        self.couple_term = couple_term

    def calculate_t1(
        self,
        *,
        noise_output,
        qubit_freq: float,
        Ej: float | None = None,
        Ec: float,
        drive_couple_type: str = "induc",
        include_drive_loss: bool = True,
        line_impedance_ohm: float = 50.0,
    ) -> dict[str, float]:
        r"""Calculate population relaxation from one thermal XY drive port.

        The circuit helper gives the zero-temperature decay rate
        ``Gamma_0 = 1/T1_drive`` for the configured inductive and/or
        capacitive coupling to the line impedance. This is the rate for the
        port seen by the qubit, treated as a short for the inductive mutual
        coupling. Its underlying positive-frequency vacuum current PSD is
        ``2hf/R``, four times the matched-load PSD returned by
        :func:`T2Sii_Double`. That factor of four belongs to this circuit
        port, not to the matched-load propagation chain used to recover the
        bath temperature.

        For one thermal bath at temperature ``T`` the upward and downward
        rates are fixed by that same vacuum rate and detailed balance:

        .. math::

            \Gamma_\uparrow = \Gamma_0 n_B(T), \qquad
            \Gamma_\downarrow = \Gamma_0 [n_B(T) + 1].

        ``gamma_down_noise`` is the stimulated-emission part (equal to
        ``gamma_up``); ``t1_noise`` is the inverse of the two stimulated
        directions only. The spontaneous vacuum term appears exactly once in
        ``gamma_drive`` and therefore in ``gamma_down``. Adding a separate
        drive-loss rate on top of the noise PSD double counts the same port.

        ``Ej`` is accepted for compatibility with older callers; the circuit
        rate follows the package's drive-line formula and uses ``Ec``.
        """
        if not include_drive_loss:
            warnings.warn(
                "include_drive_loss=False is ignored for a single thermal port. "
                "Use t1_noise for the stimulated contribution alone.",
                FutureWarning,
                stacklevel=2,
            )
        temperature = float(noise_output.white_noise_temperature)
        if not np.isfinite(temperature) or temperature < 0:
            raise ValueError("XY noise temperature must be finite and non-negative.")

        t1_drive = 1e-9 * estimate_drive_line_t1_ns(
            qubit_frequency_ghz=qubit_freq / 1e9,
            couple_term=self.couple_term,
            couple_type=drive_couple_type,
            ec=Ec,
            line_impedance_ohm=line_impedance_ohm,
        )
        gamma_drive = 1 / t1_drive
        gamma_up = gamma_drive * temp2nbar(temperature, qubit_freq)
        gamma_down = gamma_up + gamma_drive
        total_gamma = gamma_up + gamma_down
        return {
            'include_drive_loss': True,
            'gamma_up': gamma_up,
            'gamma_down_noise': gamma_up,  # stimulated emission only
            'gamma_drive': gamma_drive,
            'gamma_down': gamma_down,
            't1_noise': 1 / (2 * gamma_up) if gamma_up > 0 else np.inf,
            't1_drive': t1_drive,
            't1': 1 / total_gamma if total_gamma > 0 else np.inf,
        }

    def calculate_thermal_excitation(
        self,
        *,
        gamma_up: float,
        gamma_down: float,
        t1_us: float | None,
    ) -> tuple[float, float]:
        """Return the XY contribution to measured and XY-only populations.

        A measured population-relaxation time satisfies
        ``1/T1 = Gamma_up + Gamma_down_total``; it is already the inverse of
        the total transition rate, not a downward rate. If all upward noise
        comes from XY, the measured excited population is
        ``Gamma_up * T1``. The XY-only probability uses the two XY rates.
        Without a measured T1 both returned probabilities use XY rates.
        """
        rates = np.asarray([gamma_up, gamma_down], dtype=float)
        if np.any(~np.isfinite(rates)) or np.any(rates < 0):
            raise ValueError("Transition rates must be finite and nonnegative.")
        total_gamma = gamma_up + gamma_down
        if total_gamma <= 0:
            raise ValueError("A positive total transition rate is required.")
        xy_population = gamma_up / total_gamma
        if t1_us is None:
            return xy_population, xy_population
        if not np.isfinite(t1_us) or t1_us <= 0:
            raise ValueError("Measured population T1 must be finite and positive.")
        population = gamma_up * (t1_us * 1e-6)
        if population > 1:
            raise ValueError("XY excitation rate exceeds the measured total transition rate.")
        return population, xy_population

    def calculate_xy_current_voltage(
        self,
        *,
        phi_fraction: float,
        attenuation_setup: np.ndarray,
    ) -> XYCurrentVoltageResult:
        phi_bias = phi_fraction * Phi0

        chip_current_A = phi_bias / self.couple_term / 2
        chip_current_uA = chip_current_A * 1e6
        chip_voltage_uV = chip_current_uA * 50
        chip_power_W = chip_current_A**2 * 50
        chip_power_dBm = 10 * np.log10(chip_power_W / 1e-3)

        total_attenuation_dB = np.sum(attenuation_setup)

        chip_current_mA = chip_current_A * 1e3
        room_current_mA = chip_current_mA * 10 ** (total_attenuation_dB / 20)
        room_voltage_mV = room_current_mA * 50

        room_power_W = room_current_mA**2 * 50 / 2 / 1e3
        room_power_dBm = 10 * np.log10(room_power_W)

        return {
            'phi_bias': phi_bias,
            'chip_current_uA': chip_current_uA,
            'chip_voltage_uV': chip_voltage_uV,
            'chip_power_dBm': chip_power_dBm,
            'total_attenuation_dB': total_attenuation_dB,
            'room_current_mA': room_current_mA,
            'room_voltage_mV': room_voltage_mV,
            'room_power_dBm': room_power_dBm,
        }


class ReadoutCavityAnalyzer:
    """Core readout-cavity analysis used behind the R-side facade."""

    def __init__(self, *, couple_term: float):
        self.couple_term = couple_term

    def calculate_nbar(
        self,
        *,
        noise_output,
        read_freq: float,
        heat_temperature_k: float | None = None,
    ) -> float:
        chain_temperature_k = np.asarray(
            noise_output.white_noise_temperature,
            dtype=float,
        )
        if chain_temperature_k.ndim == 0:
            chain_temperature_k = float(chain_temperature_k)
        if heat_temperature_k is None:
            effective_temperature_k = chain_temperature_k
        else:
            try:
                heat_temperature_k = float(heat_temperature_k)
            except (TypeError, ValueError) as exc:
                raise ValueError('heat_temperature_k must be numeric.') from exc
            if not np.isfinite(heat_temperature_k) or heat_temperature_k < 0:
                raise ValueError('heat_temperature_k must be finite and non-negative.')
            chain_psd = T2Sii_Double(chain_temperature_k, read_freq)
            heat_psd = T2Sii_Double(heat_temperature_k, read_freq)
            effective_temperature_k = Sii2T_Double(
                0.5 * (chain_psd + heat_psd),
                read_freq,
            )
        return temp2nbar(effective_temperature_k, read_freq)

    def calculate_tphi_cal(self, *, n_bar: float, kappa: float, chi: float) -> float:
        eta = kappa**2 / (kappa**2 + 4 * chi**2)
        nbar_th = n_bar * eta
        gamma_phi = nbar_th * (nbar_th + 1) * 4 * chi**2 / kappa
        return 1.0 / gamma_phi if gamma_phi > 1e-15 else np.inf

    @staticmethod
    def calculate_cpmg_integral(*, tau: np.ndarray, N: int, kappa: float, len_pi: float) -> float:
        tau_in = np.atleast_1d(tau)
        num_time_points = tau_in.shape[0]

        num_events = 2 * N + 2
        t = np.zeros((num_events, num_time_points))
        c = np.zeros(num_events)

        c[0] = 1.0
        t[0, :] = 0.0

        j_indices = np.arange(1, N + 1)
        delta_j = (2 * j_indices - 1) / N
        coeffs_j = (-1.0) ** j_indices

        c[1 : N + 1] = coeffs_j
        c[N + 1 : 2 * N + 1] = coeffs_j

        pulse_centers = np.outer(delta_j, tau_in)

        t[1 : N + 1, :] = pulse_centers - len_pi / 2.0
        t[N + 1 : 2 * N + 1, :] = pulse_centers + len_pi / 2.0

        c[-1] = (-1.0) ** (N + 1)
        t[-1, :] = tau_in
        dt_tensor = np.abs(t[:, None, :] - t[None, :, :])
        kernel_tensor = kappa * dt_tensor + np.exp(-kappa * dt_tensor)

        c_matrix = np.outer(c, c)
        c_tensor = c_matrix[:, :, np.newaxis]

        total_sum = np.sum(c_tensor * kernel_tensor, axis=(0, 1))

        prefactor = -1.0 / (8.0 * (kappa * tau_in) ** 2)
        result = prefactor * total_sum

        if np.ndim(tau) == 0:
            return result.item()

        return result

    @staticmethod
    def _calculate_thermal_photon_number(*, n_bar: float, kappa: float, chi: float) -> float:
        eta = kappa**2 / (kappa**2 + 4 * chi**2)
        return n_bar * eta

    def calculate_readcavity_psd(
        self,
        *,
        n_bar: float,
        kappa: float,
        chi: float,
        noise_freq: np.ndarray | None = None,
    ) -> np.ndarray:
        if noise_freq is None:
            noise_freq = np.logspace(-2, np.log10(kappa / np.pi), 100)

        nbar_th = self._calculate_thermal_photon_number(n_bar=n_bar, kappa=kappa, chi=chi)
        return (
            2
            * nbar_th
            * (nbar_th + 1)
            * (2 * chi) ** 2
            * (2 * kappa)
            / (noise_freq**2 + kappa**2)
        )

    def calculate_read_dephase(
        self,
        *,
        n_bar: float,
        kappa: float,
        chi: float,
        experiment: str = "Ramsey",
        delay_list: np.ndarray = np.linspace(10, 10e3, 100) * 1e-9,
        N: int = 100,
        len_pi: float = 100e-9,
    ) -> np.ndarray:
        nbar_th = self._calculate_thermal_photon_number(n_bar=n_bar, kappa=kappa, chi=chi)
        if experiment == "Ramsey":
            dfactor = (
                8
                * chi**2
                * nbar_th
                * (nbar_th + 1)
                * (kappa * delay_list - 1 + np.exp(-kappa * delay_list))
                / (kappa**2)
            )
            return np.exp(-dfactor / 2)

        if experiment == "SpinEcho":
            dfactor = (
                8
                * chi**2
                * nbar_th
                * (nbar_th + 1)
                * (kappa * delay_list - 3 + 4 * np.exp(-kappa * delay_list / 2) - np.exp(-kappa * delay_list))
                / (kappa**2)
            )
            return np.exp(-dfactor / 2)

        if experiment == "CPMG":
            dfactor = self.calculate_cpmg_integral(tau=delay_list, N=N, kappa=kappa, len_pi=len_pi)
            return np.exp(-dfactor * 4 * chi**2 * nbar_th * (nbar_th + 1))

        raise ValueError(f"Unknown experiment type: {experiment}")


__all__ = [
    'ReadoutCavityAnalyzer',
    'XYRelaxationAnalyzer',
    'ZDephasingAnalyzer',
    'estimate_coupler_limited_qubit_t1',
    'estimate_coupler_limited_qubit_t1_combined',
]
