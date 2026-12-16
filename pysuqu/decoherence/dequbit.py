"""
Lib for calculation of decoherence of superconducting qubit.


"""
# import
from functools import lru_cache
import inspect
import warnings

import numpy as np
import scipy as sp
from typing import Optional, Callable, Tuple, List, Union, Literal, Sequence
# local lib
from ..funclib.mathlib import *
from ..funclib.noisemodel import Sii_A2dBm, Sii2T_Double, Sii_D2S, T2Sii_Double, nbar2temp, temp2nbar
from ..qubit.base import AbstractQubit, Phi0
from .analysis import ReadoutCavityAnalyzer, XYRelaxationAnalyzer, ZDephasingAnalyzer
from .electronics import ElectronicNoise
from .formatting import (
    format_coupler_tphi1_report,
    format_bias_current_voltage_report,
    format_readout_nbar_report,
    format_readout_tphi_report,
    format_xy_current_voltage_report,
    format_xy_t1_report,
    format_xy_thermal_excitation_report,
    format_z_tphi1_report,
    format_z_tphi2_report,
)
from .plotting import plot_read_tphi_fit, plot_z_tphi2_fit, plot_z_tphi2_multipsd_fit
from .results import BiasCurrentVoltageResult, T1Result, TphiResult, XYCurrentVoltageResult

Euler_gamma = 0.577216

class Decoherence:
    """
    Base class for superconducting qubit decoherence models.
    
    Purpose:
        Provides a unified framework for decoherence calculations, handling initialization
        of qubit and electronic noise models. All specific noise types inherit from this class.
    
    Args:
        psd_freq (np.ndarray | float): Frequency array for noise power spectral density (PSD) [Hz]
        psd_S (np.ndarray | float): Noise power spectral density values [units depend on noise type]
        couple_term (float): Coupling strength parameter (interpretation varies by subclass)
        couple_type (str): Coupling type identifier ('z' | 'xy' | 'r')
        noise_type (str): Noise type, default '1f' ('1f' | 'white' | 'constant')
        noise_prop (str): Noise propagation mode, default 'single'
        T_setup (np.ndarray): Temperature setup [K], default [290, 45, 3.5, 0.9, 0.1, 0.01]
        attenuation_setup (np.ndarray): Attenuation setup [dB], default [10, 3, 10, 10, 0, 0]
        qubit_freq (float): Qubit frequency [Hz], default 5e9
        qubit_freq_max (float): Maximum frequency [Hz], default equals qubit_freq
        qubit_anharm (float): Anharmonicity [Hz], default -250e6
        qubit_type (str): Qubit type, default 'Transmon'
        energy_trunc_level (int): Energy truncation level, default 12
        is_spectral (bool): Whether to use spectral analysis, default True
    
    Note:
        This class is typically not instantiated directly. Use subclasses:
        ZNoiseDecoherence, XYNoiseDecoherence, or RNoiseDecoherence.
    """
    def __init__(
        self,
        psd_freq: Union[np.ndarray, float],
        psd_S: Union[np.ndarray, float],
        couple_term: float,
        couple_type: str,
        noise_type: str = '1f',
        noise_prop: str = 'single',
        T_setup: np.ndarray = np.array([290, 45, 3.5, 0.9, 0.1, 0.01]),
        attenuation_setup: np.ndarray = np.array([10, 3, 10, 10, 0, 0]),
        qubit_freq_max: float = None,
        qubit_anharm: float = -250e6,
        qubit_freq: float = 5e9,
        qubit_type: str = 'Transmon',
        energy_trunc_level: int = 12,
        is_spectral: bool = True,
        is_print: bool = True,
        qubit_builder: Optional[Callable[..., object]] = None,
        noise_builder: Optional[Callable[..., object]] = None,
        *args, **kwargs
    ):
        self.couple_term = couple_term
        self.couple_type = couple_type
        self.psd_freq = psd_freq
        self.psd_S = psd_S
        self.noise_prop = noise_prop
        self.T_setup = T_setup
        self.attenuation_setup = attenuation_setup
        
        self.qubit_freq = qubit_freq
        self.qubit_freq_max = qubit_freq_max if qubit_freq_max is not None else qubit_freq
        self.qubit_anharm = qubit_anharm
        self.qubit_type = qubit_type
        self.energy_trunc_level = energy_trunc_level
        self.is_spectral = is_spectral
        self._default_is_print = bool(is_print)
        self._qubit_builder = qubit_builder or AbstractQubit
        self._noise_builder = noise_builder or ElectronicNoise
        self.noise_type = self._resolve_noise_type(
            is_spectral=self.is_spectral,
            noise_type=noise_type,
        )
        
        # Initialize models
        self.refresh_model(*args, is_print=is_print, **kwargs)

    @staticmethod
    def _inspect_builder_signature(builder) -> tuple[bool, frozenset[str]]:
        try:
            signature = inspect.signature(builder)
        except (TypeError, ValueError):
            return True, frozenset()

        for parameter in signature.parameters.values():
            if parameter.kind == inspect.Parameter.VAR_KEYWORD:
                return True, frozenset()

        allowed_kwargs = {
            parameter.name
            for parameter in signature.parameters.values()
            if parameter.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        }
        return False, frozenset(allowed_kwargs)

    @staticmethod
    @lru_cache(maxsize=32)
    def _inspect_builder_signature_cached(builder) -> tuple[bool, frozenset[str]]:
        return Decoherence._inspect_builder_signature(builder)

    @staticmethod
    def _get_builder_signature_info(builder) -> tuple[bool, frozenset[str]]:
        try:
            return Decoherence._inspect_builder_signature_cached(builder)
        except TypeError:
            return Decoherence._inspect_builder_signature(builder)

    @staticmethod
    def _builder_accepts_kwarg(builder, kwarg: str) -> bool:
        accepts_var_kwargs, allowed_kwargs = Decoherence._get_builder_signature_info(builder)
        return accepts_var_kwargs or kwarg in allowed_kwargs

    @staticmethod
    def _filter_builder_kwargs(builder, kwargs: dict[str, object]) -> dict[str, object]:
        accepts_var_kwargs, allowed_kwargs = Decoherence._get_builder_signature_info(builder)
        if accepts_var_kwargs:
            return dict(kwargs)

        return {key: value for key, value in kwargs.items() if key in allowed_kwargs}

    @staticmethod
    def _resolve_noise_type(*, is_spectral: bool, noise_type: str) -> str:
        if not is_spectral:
            return 'constant'

        return noise_type

    def _resolve_is_print(self, is_print: Optional[bool]) -> bool:
        if is_print is None:
            return self._default_is_print

        return bool(is_print)

    def _build_qubit(self, *args, is_print: Optional[bool] = None, **kwargs):
        resolved_is_print = self._resolve_is_print(is_print)
        builder_kwargs = self._filter_builder_kwargs(
            self._qubit_builder,
            {
                **kwargs,
                'frequency': self.qubit_freq,
                'anharmonicity': self.qubit_anharm,
                'frequency_max': self.qubit_freq_max,
                'qubit_type': self.qubit_type,
                'energy_trunc_level': self.energy_trunc_level,
            },
        )
        if self._builder_accepts_kwarg(self._qubit_builder, 'is_print'):
            builder_kwargs['is_print'] = resolved_is_print

        return self._qubit_builder(*args, **builder_kwargs)

    def _build_noise_for_psd(
        self,
        psd_freq,
        psd_S,
        *args,
        is_print: Optional[bool] = None,
        **kwargs,
    ):
        resolved_is_print = self._resolve_is_print(is_print)
        builder_kwargs = self._filter_builder_kwargs(
            self._noise_builder,
            {
                **kwargs,
                'psd_freq': psd_freq,
                'psd_S': psd_S,
                'noise_type': self.noise_type,
                'noise_prop': self.noise_prop,
                'T_setup': self.T_setup,
                'attenuation_setup': self.attenuation_setup,
                'is_spectral': self.is_spectral,
            },
        )
        if self._builder_accepts_kwarg(self._noise_builder, 'is_print'):
            builder_kwargs['is_print'] = resolved_is_print

        return self._noise_builder(*args, **builder_kwargs)

    def _build_noise(self, *args, is_print: Optional[bool] = None, **kwargs):
        return self._build_noise_for_psd(
            self.psd_freq,
            self.psd_S,
            *args,
            is_print=is_print,
            **kwargs,
        )

    def refresh_model(self, *args, is_print: Optional[bool] = None, **kwargs):
        """Rebuild the qubit and noise dependencies from the current model state.

        The qubit and noise builders each receive only the keyword arguments they
        declare, so qubit-only refresh hints do not leak into the noise builder
        and vice versa. Non-spectral refreshes also normalize the facade-level
        `noise_type` back to the public `constant` contract before rebuilding
        the `ElectronicNoise` dependency.
        """
        resolved_is_print = self._resolve_is_print(is_print)
        self.noise_type = self._resolve_noise_type(
            is_spectral=self.is_spectral,
            noise_type=self.noise_type,
        )
        self.qubit = self._build_qubit(*args, is_print=resolved_is_print, **kwargs)
        self.noise = self._build_noise(*args, is_print=resolved_is_print, **kwargs)

    @staticmethod
    def _emit_report(lines: tuple[str, ...], *, is_print: bool) -> None:
        if is_print:
            for line in lines:
                print(line)

    def _generate_transfunc(self, experiment: str = 'Ramsey', tau: float = 100e-9, N: int = 100, len_pi: float = 100e-9) -> Callable:
        """Generate transfer function for qubit experiments (filter function)."""
        if experiment == 'Ramsey':
            return lambda f: ramsey_transfunc(f, tau)
        elif experiment == 'SpinEcho':
            return lambda f: echo_transfunc(f, tau)
        elif experiment == 'CPMG':
            return lambda f: cpmg_transfunc(f, tau, N, len_pi)
        else:
            raise ValueError(f"Unknown experiment type: {experiment}")

    def cal_dephase(self, psd: np.ndarray, sensitivity_factor: float, noise_freq: np.ndarray = None, experiment: str = 'Ramsey', delay_list: np.ndarray = np.linspace(10, 10e3, 100)*1e-9, *, N: int = 100, len_pi: float = 100e-9, integration_method: str = "continuous") -> np.ndarray:
        """
        Generic calculation for dephasing probability decay P(t).
        
        Args:
            psd: Noise power spectral density.
            sensitivity_factor: The pre-factor determining coupling strength (e.g. dOmega/dPhi * M or chi).
                                This should be the FULL coefficient entering the integral, excluding the factor of 2 if applicable.
                                Formula used: decay = exp( - integral( S(w) * |F(w)|^2 ) * (2 * factor)^2 / 2 )
            integration_method: 'continuous' uses log-log PSD interpolation and adaptive quadrature.
                                'discrete' preserves the legacy sparse-grid integration.
        """
        p1_list = []
        if noise_freq is None:
            noise_freq = self.noise.output_stage.frequency

        # Prepare the PSD once per dephasing curve.  The integration rules and
        # filter functions remain unchanged; this only avoids repeating sorting,
        # filtering, spline construction and decade-node generation for every
        # delay value.
        if integration_method == "continuous":
            prepared_psd = PreparedFilteredPSD.for_continuous(noise_freq, psd)
        elif integration_method == "discrete":
            prepared_psd = PreparedFilteredPSD.for_discrete(noise_freq, psd)
        else:
            raise ValueError("integration_method must be 'continuous' or 'discrete'.")
        
        delay_array = np.asarray(delay_list, dtype=float).reshape(-1)
        vectorizable_delays = (
            delay_array.size
            and np.all(np.isfinite(delay_array))
            and (experiment != 'CPMG' or np.all(delay_array > 0.0))
        )
        if integration_method == "continuous" and experiment in {
            'Ramsey', 'SpinEcho', 'CPMG'
        } and vectorizable_delays:
            # The three built-in filters are vectorizable in ``tau``.  A single
            # quad_vec traversal therefore computes every delay while retaining
            # the same spline, breakpoints and adaptive tolerances as the scalar
            # reference implementation.  Arbitrary future experiments continue
            # through the scalar callback path below.
            if experiment == 'Ramsey':
                vector_filter = lambda freq: ramsey_transfunc(freq, delay_array)
            elif experiment == 'SpinEcho':
                vector_filter = lambda freq: echo_transfunc(freq, delay_array)
            else:
                vector_filter = lambda freq: cpmg_transfunc(
                    freq, delay_array, N, len_pi
                )
            dfactors = prepared_psd.integrate_continuous_many(
                vector_filter, delay_array.size
            )
            p1_list = np.exp(-dfactors * (sensitivity_factor * 2)**2 / 2).tolist()
        else:
            for tau in delay_array:
                trans_func = self._generate_transfunc(experiment, tau, N, len_pi)
                if integration_method == "continuous":
                    dfactor = prepared_psd.integrate_continuous(trans_func)
                elif integration_method == "discrete":
                    dfactor = integrate_square_large_span(
                        noise_freq,
                        psd,
                        trans_func,
                        method='log',
                        _prepared=prepared_psd,
                    )
                exponent = -dfactor * (sensitivity_factor * 2)**2 / 2
                p1_list.append(np.exp(exponent))
            
        return np.array(p1_list)


class ZNoiseDecoherence(Decoherence):
    """
    Longitudinal (Z) noise decoherence handler (flux noise).
    
    Physical Scenario:
        - Flux noise couples to qubit via mutual inductance
        - Primarily affects pure dephasing time Tphi (T2*)
        - Suitable for Ramsey, SpinEcho, CPMG experiment analysis
    
    Args:
        psd_freq (np.ndarray): Noise frequency array [Hz] (required)
        psd_S (np.ndarray): Noise power spectral density [1/Hz] (required)
        couple_term (float): Mutual inductance M [H], default 1.5e-12 (required)
            Physical meaning: Mutual inductance between flux control line and qubit
        couple_type (str): Fixed to 'z' (auto-set, do not provide)
        noise_type (str): Noise type, default '1f' ('1f' | 'white' | 'constant')
        noise_prop (str): Noise propagation mode, default 'single'
        T_setup (np.ndarray): Temperature setup [K], default [290, 45, 3.5, 0.9, 0.1, 0.01]
        attenuation_setup (np.ndarray): Attenuation setup [dB], default [10, 3, 10, 10, 0, 0]
        qubit_freq (float): Qubit frequency [Hz], default 5e9
        qubit_freq_max (float): Maximum qubit frequency [Hz], default equals qubit_freq
        qubit_anharm (float): Anharmonicity [Hz], default -250e6
        qubit_type (str): Qubit type, default 'Transmon'
        energy_trunc_level (int): Energy truncation level, default 12
        is_spectral (bool): Whether to use spectral analysis, default True
    
    Key Methods:
        cal_tphi1(idle_freq, is_print) -> float
            Calculate pure dephasing time Tphi1 [s] in white noise limit
            
        cal_tphi2(method, experiment, delay_list, idle_freq, cut_point, is_plot, is_print) -> TphiResult
            Calculate Tphi2 [s] dominated by 1/f noise
            - method: 'fit' (numerical fitting) or 'cal' (analytical formula)
            - experiment: 'Ramsey' | 'SpinEcho' | 'CPMG'
            - idle_freq: Idle frequency point [Hz] for sensitivity calculation
            - cut_point: List of frequency boundaries for segmented analysis

        cal_tphi_multipsd(psd_list, psd_freq_list, labels, ...) -> dict[str, TphiResult]
            Compare several PSD conditions using one qubit configuration and plot
            their simulated and fitted dephasing curves in one figure

        cal_bias_current_voltage(phi_fraction, is_print) -> dict
            Calculate bias current and voltage at chip and room temperature ends
            - phi_fraction: Flux bias as fraction of Phi0 (0.25 for qubit, 0.5 for coupler)
            - Returns dictionary with all calculated values
    
    Example Usage:
        ```python
        z_noise = ZNoiseDecoherence(
            psd_freq=freq_array,          # Noise frequency array [Hz]
            psd_S=psd_array,              # Noise PSD [1/Hz]
            couple_term=1.5e-12,          # Mutual inductance [H]
            qubit_freq=5e9,               # Qubit frequency [Hz]
            qubit_anharm=-250e6,          # Anharmonicity [Hz]
        )
        tphi1 = z_noise.cal_tphi1(idle_freq=5e9)
        tphi2_result = z_noise.cal_tphi2(experiment='Ramsey', idle_freq=5e9)
        # Calculate bias current/voltage
        chip_results = z_noise.cal_bias_current_voltage(phi_fraction=0.25)  # Qubit
        coupler_results = z_noise.cal_bias_current_voltage(phi_fraction=0.5)  # Coupler
        ```
    """
    def __init__(
        self,
        *args,
        couple_term: float = 1.5e-12,
        kappa: float = 6e6,
        z_analyzer_builder: Optional[Callable[..., object]] = None,
        **kwargs,
    ):
        couple_type='z'
        self._z_analyzer_builder = z_analyzer_builder or ZDephasingAnalyzer
        super().__init__(*args, couple_term=couple_term, couple_type=couple_type, **kwargs)
        self.z_analyzer = self._build_z_analyzer()
        self._update_sensitivity()

    def _build_z_analyzer(self):
        return self._z_analyzer_builder(couple_term=self.couple_term)

    def refresh_model(self, *args, is_print: Optional[bool] = None, **kwargs):
        super().refresh_model(*args, is_print=is_print, **kwargs)
        # Ensure sensitivity is updated whenever model is refreshed
        if hasattr(self, 'qubit'): 
            self._update_sensitivity()

    def _update_sensitivity(self):
        """Calculates flux sensitivity dOmega/dPhi."""
        sense, _ = self.qubit.calculate_sensitivity_at_detuning(mode='brief')
        self.qubit_sensibility = sense * 2e9 * pi / Phi0

    def get_sensitivity_at_idle(self, idle_freq: float = None) -> float:
        if idle_freq is None:
            return self.qubit_sensibility
        else:
            sense, _ = self.qubit.calculate_sensitivity_at_detuning((self.qubit_freq - idle_freq) / 1e9, mode='brief')
            return sense * 2e9 * pi / Phi0

    @staticmethod
    def _extract_frequency_sensitivity_ghz_per_phi0(sensitivity) -> float:
        if hasattr(sensitivity, 'sensitivity_value'):
            sensitivity = sensitivity.sensitivity_value
        return float(sensitivity)

    @staticmethod
    def _frequency_sensitivity_to_rad_per_wb(
        sensitivity,
        *,
        unit: str = 'GHz/Phi0',
    ) -> float:
        value = ZNoiseDecoherence._extract_frequency_sensitivity_ghz_per_phi0(
            sensitivity
        )
        unit_key = unit.lower().replace(' ', '').replace('_', '')
        if unit_key in {'ghz/phi0', 'ghzperphi0'}:
            return value * 2e9 * pi / Phi0
        if unit_key in {'hz/phi0', 'hzperphi0'}:
            return value * 2 * pi / Phi0
        if unit_key in {'rad/s/wb', 'rads/wb', 'radpersecondperwb'}:
            return value

        raise ValueError(
            "sensitivity_unit must be 'GHz/Phi0', 'Hz/Phi0', or 'rad/s/Wb'."
        )

    @staticmethod
    def _rad_per_wb_to_ghz_per_phi0(sensitivity_rad_per_wb: float) -> float:
        return float(sensitivity_rad_per_wb) * Phi0 / (2e9 * pi)

    def cal_tphi1(
        self,
        idle_freq: float = None,
        sensitivity: float = None,
        *,
        sensitivity_unit: str = 'GHz/Phi0',
        is_print: bool = True,
    ) -> float:
        """Calculate pure dephasing Tphi1 (White noise limit)."""
        noise_output = self.noise.output_stage
        if sensitivity is None:
            sens = self.get_sensitivity_at_idle(idle_freq)
        else:
            sens = self._frequency_sensitivity_to_rad_per_wb(
                sensitivity,
                unit=sensitivity_unit,
            )

        self.tphi1 = self.z_analyzer.calculate_tphi1(
            noise_output=noise_output,
            sensitivity=sens,
        )
        if is_print:
            self._emit_report(
                format_z_tphi1_report(
                    idle_freq=idle_freq,
                    sensitivity=sens,
                    couple_term=self.couple_term,
                    noise_output=noise_output,
                    tphi1=self.tphi1,
                ),
                is_print=True,
        )
        return self.tphi1

    def cal_coupler_tphi1(
        self,
        coupler_model=None,
        *,
        coupler_flux_point: Optional[float] = None,
        sensitivity=None,
        sensitivity_unit: str = 'GHz/Phi0',
        method: str = 'numerical',
        flux_step: float = 1e-4,
        qubit_idx: Optional[int] = None,
        qubit_fluxes: Optional[list[float]] = None,
        is_print: bool = True,
        is_plot: bool = False,
    ) -> float:
        """Calculate qubit Tphi1 limited by coupler-flux-line current noise.

        `self.couple_term` is interpreted as the mutual inductance between the
        coupler flux line and the coupler loop. When `sensitivity` is omitted,
        `coupler_model` must provide `cal_coupler_sensitivity(...)`, such as an
        `FGF1V1Coupling` instance. The public multi-qubit sensitivity is
        expected in GHz/Phi0 and converted internally to rad/s/Wb.
        """
        sensitivity_result = sensitivity
        if sensitivity_result is None:
            if coupler_model is None:
                raise ValueError(
                    'coupler_model is required when sensitivity is not provided.'
                )
            if coupler_flux_point is None:
                raise ValueError(
                    'coupler_flux_point is required when sensitivity is not provided.'
                )
            if not hasattr(coupler_model, 'cal_coupler_sensitivity'):
                raise TypeError(
                    'coupler_model must provide cal_coupler_sensitivity(...).'
                )

            sensitivity_result = coupler_model.cal_coupler_sensitivity(
                coupler_flux_point=coupler_flux_point,
                method=method,
                flux_step=flux_step,
                qubit_idx=qubit_idx,
                qubit_fluxes=qubit_fluxes,
                is_print=False,
                is_plot=is_plot,
            )

        sensitivity_rad_per_wb = self._frequency_sensitivity_to_rad_per_wb(
            sensitivity_result,
            unit=sensitivity_unit,
        )
        sensitivity_ghz_per_phi0 = (
            self._extract_frequency_sensitivity_ghz_per_phi0(sensitivity_result)
            if sensitivity_unit.lower().replace(' ', '').replace('_', '')
            in {'ghz/phi0', 'ghzperphi0'}
            else self._rad_per_wb_to_ghz_per_phi0(sensitivity_rad_per_wb)
        )

        self.coupler_tphi1 = self.z_analyzer.calculate_tphi1(
            noise_output=self.noise.output_stage,
            sensitivity=sensitivity_rad_per_wb,
        )
        self.coupler_sensitivity_result = sensitivity_result
        self.coupler_sensitivity_ghz_per_phi0 = sensitivity_ghz_per_phi0
        self.coupler_sensitivity_rad_per_wb = sensitivity_rad_per_wb
        self.coupler_tphi1_result = TphiResult(
            value=self.coupler_tphi1,
            metadata={
                'method': method,
                'source': 'coupler-flux',
                'coupler_flux_point': coupler_flux_point,
                'flux_step': flux_step,
                'qubit_idx': qubit_idx,
                'qubit_fluxes': None if qubit_fluxes is None else list(qubit_fluxes),
                'sensitivity_ghz_per_phi0': sensitivity_ghz_per_phi0,
                'sensitivity_rad_per_wb': sensitivity_rad_per_wb,
                'mutual_inductance': self.couple_term,
            },
        )

        if is_print:
            self._emit_report(
                format_coupler_tphi1_report(
                    coupler_flux_point=coupler_flux_point,
                    qubit_idx=qubit_idx,
                    qubit_fluxes=qubit_fluxes,
                    sensitivity_ghz_per_phi0=sensitivity_ghz_per_phi0,
                    sensitivity_rad_per_wb=sensitivity_rad_per_wb,
                    couple_term=self.couple_term,
                    noise_output=self.noise.output_stage,
                    tphi1=self.coupler_tphi1,
                ),
                is_print=True,
            )

        return self.coupler_tphi1

    def cal_coupler_tphi1_combined(
        self,
        *,
        gate_sensitivity,
        off_sensitivity,
        couplers_per_qubit: int,
        sensitivity_unit: str = 'GHz/Phi0',
        is_print: bool = True,
    ) -> TphiResult:
        """Combine gate/off coupler Tphi limits by adding independent rates.

        One coupler uses ``gate_sensitivity`` and the remaining
        ``couplers_per_qubit - 1`` couplers use ``off_sensitivity``. Each
        single-coupler Tphi is evaluated through :meth:`cal_coupler_tphi1`.
        """
        if isinstance(couplers_per_qubit, (bool, np.bool_)) or not isinstance(
            couplers_per_qubit,
            (int, np.integer),
        ):
            raise ValueError('couplers_per_qubit must be a positive integer.')
        couplers_per_qubit = int(couplers_per_qubit)
        if couplers_per_qubit <= 0:
            raise ValueError('couplers_per_qubit must be a positive integer.')

        sensitivities = {}
        for label, sensitivity in (
            ('gate_sensitivity', gate_sensitivity),
            ('off_sensitivity', off_sensitivity),
        ):
            try:
                sensitivity_rad_per_wb = self._frequency_sensitivity_to_rad_per_wb(
                    sensitivity,
                    unit=sensitivity_unit,
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f'{label} must be a finite scalar.') from exc
            if not np.isfinite(sensitivity_rad_per_wb):
                raise ValueError(f'{label} must be a finite scalar.')
            sensitivities[label] = sensitivity_rad_per_wb

        gate_sensitivity_ghz_per_phi0 = self._rad_per_wb_to_ghz_per_phi0(
            sensitivities['gate_sensitivity']
        )
        off_sensitivity_ghz_per_phi0 = self._rad_per_wb_to_ghz_per_phi0(
            sensitivities['off_sensitivity']
        )

        tphi_gate_s = float(
            self.cal_coupler_tphi1(
                sensitivity=gate_sensitivity,
                sensitivity_unit=sensitivity_unit,
                is_print=False,
            )
        )
        tphi_off_s = float(
            self.cal_coupler_tphi1(
                sensitivity=off_sensitivity,
                sensitivity_unit=sensitivity_unit,
                is_print=False,
            )
        )
        for label, value in (
            ('gate Tphi', tphi_gate_s),
            ('off Tphi', tphi_off_s),
        ):
            if np.isnan(value) or value <= 0 or (np.isinf(value) and value < 0):
                raise ValueError(f'computed {label} must be positive.')

        gamma_gate_s_inv = 1 / tphi_gate_s
        gamma_off_s_inv = 1 / tphi_off_s
        gamma_total_s_inv = gamma_gate_s_inv + (
            couplers_per_qubit - 1
        ) * gamma_off_s_inv
        tphi_total_s = np.inf if gamma_total_s_inv == 0 else 1 / gamma_total_s_inv
        result = TphiResult(
            value=tphi_total_s,
            metadata={
                'method': 'inverse_rate_sum',
                'source': 'coupler-flux',
                'assumption': 'one_gate_and_remaining_off_couplers',
                'couplers_per_qubit': couplers_per_qubit,
                'gate_coupler_count': 1,
                'off_coupler_count': couplers_per_qubit - 1,
                'gate_sensitivity': gate_sensitivity_ghz_per_phi0,
                'off_sensitivity': off_sensitivity_ghz_per_phi0,
                'gate_sensitivity_ghz_per_phi0': gate_sensitivity_ghz_per_phi0,
                'off_sensitivity_ghz_per_phi0': off_sensitivity_ghz_per_phi0,
                'sensitivity_unit': sensitivity_unit,
            },
            fit_diagnostics={
                'tphi_gate_s': tphi_gate_s,
                'tphi_off_s': tphi_off_s,
                'gamma_gate_s_inv': gamma_gate_s_inv,
                'gamma_off_s_inv': gamma_off_s_inv,
                'gamma_total_s_inv': gamma_total_s_inv,
                'rate_gate_s_inv': gamma_gate_s_inv,
                'rate_off_s_inv': gamma_off_s_inv,
                'rate_total_s_inv': gamma_total_s_inv,
                'tphi_total_s': tphi_total_s,
            },
        )
        self.coupler_tphi1_combined_result = result
        if is_print:
            print(
                'Coupler mixed-state Tphi1: '
                f'{tphi_total_s * 1e6:.6f} us '
                f'(gate={tphi_gate_s * 1e6:.6f} us, '
                f'off={tphi_off_s * 1e6:.6f} us, '
                f'N={couplers_per_qubit})'
            )
        return result

    def cal_bias_current_voltage(
        self,
        phi_fraction: float = 0.25,
        is_print: bool = True,
    ) -> BiasCurrentVoltageResult:
        """Calculate the stable Z-bias current/voltage mapping.

        Args:
            phi_fraction: Fraction of `Phi0` used for the bias flux. Use `0.25` for
                qubit bias and `0.5` for coupler bias.
            is_print: Whether to emit the formatted display report.

        Returns:
            BiasCurrentVoltageResult: Public mapping with `phi_bias` in Wb,
            chip-end current in `uA`, chip-end voltage in `mV`, total attenuation
            in `dB`, room-end current in `mA`, room-end voltage in `mV`, and
            room-end power in `dBm`.
        """
        results = self.z_analyzer.calculate_bias_current_voltage(
            phi_fraction=phi_fraction,
            attenuation_setup=self.attenuation_setup,
        )

        self._emit_report(
            format_bias_current_voltage_report(phi_fraction=phi_fraction, results=results),
            is_print=is_print,
        )

        return results

    def cal_coupler_bias_current_voltage(
        self,
        coupler_flux_point: float = 0.5,
        is_print: bool = True,
    ) -> BiasCurrentVoltageResult:
        """Calculate coupler Z-bias current/voltage for a coupler flux point.

        This is a named wrapper around `cal_bias_current_voltage()`. Build this
        `ZNoiseDecoherence` instance with the coupler-line mutual inductance as
        `couple_term`.
        """
        return self.cal_bias_current_voltage(
            phi_fraction=coupler_flux_point,
            is_print=is_print,
        )


    def _build_tphi2_result(
        self,
        *,
        value: float,
        method: str,
        experiment: str,
        fit_diagnostics: Optional[dict[str, object]] = None,
        metadata: Optional[dict[str, object]] = None,
    ) -> TphiResult:
        diagnostics = {'segments': {}}
        if fit_diagnostics is not None:
            diagnostics.update(fit_diagnostics)

        result_metadata = {
            'method': method,
            'experiment': experiment,
            'source': 'z-control',
        }
        if metadata is not None:
            result_metadata.update(metadata)

        return TphiResult(
            value=value,
            metadata=result_metadata,
            fit_diagnostics=diagnostics,
        )

    def _calculate_tphi2_from_noise_output(
        self,
        *,
        noise_output,
        sensitivity_factor: float,
        method: str,
        experiment: str,
        delay_list: np.ndarray,
        N: int,
        len_pi: float,
        p0: Optional[List[float]],
        bounds: Optional[Tuple],
        cut_point: Sequence[float],
        fit_mode: Literal['both', 'gauss'],
        integration_method: str,
        result_metadata: Optional[dict[str, object]] = None,
    ) -> tuple[TphiResult, Optional[dict[str, object]]]:
        if method == 'fit':
            if fit_mode == 'both':
                fit_func = tphi_decay
                if p0 is None:
                    p0 = [100e-6, 3e-6, 1.]
                if bounds is None:
                    bounds = ([0, 0, 0.5], [np.inf, np.inf, 1.4])
            elif fit_mode == 'gauss':
                fit_func = gaussian_decay
                if p0 is None:
                    p0 = [5e-6, 1.]
                if bounds is None:
                    bounds = ([0, 0.5], [np.inf, 1.4])
            else:
                raise ValueError(f"Invalid fit_mode: {fit_mode}. Must be 'both' or 'gauss'.")

            if len(p0) != len(bounds[0]):
                raise ValueError(f"Length mismatch: p0 ({len(p0)}) vs bounds ({len(bounds[0])})")

            noise_freq_all = noise_output.frequency
            psd_all = noise_output.psd_single

            def _compute_segment(f_mask):
                if not np.any(f_mask):
                    empty_popt = np.full(len(p0), np.inf)
                    empty_pcov = np.full((len(p0), len(p0)), np.inf)
                    return empty_popt, np.zeros_like(delay_list), empty_pcov

                _freq = noise_freq_all[f_mask]
                _psd = psd_all[f_mask]
                _p1_list = self.cal_dephase(
                    psd=_psd,
                    sensitivity_factor=sensitivity_factor,
                    noise_freq=_freq,
                    experiment=experiment,
                    delay_list=delay_list,
                    N=N,
                    len_pi=len_pi,
                    integration_method=integration_method,
                )

                try:
                    _popt, _pcov = fit_decay(
                        delay_list,
                        _p1_list,
                        fit_func,
                        p0=p0,
                        bounds=bounds,
                    )
                except RuntimeError:
                    _popt = np.full(len(p0), np.inf)
                    _pcov = np.full((len(p0), len(p0)), np.inf)
                return _popt, _p1_list, _pcov

            popt, dephase, pcov = _compute_segment(
                np.ones(len(noise_freq_all), dtype=bool)
            )
            tphi2 = float(popt[1])
            tphi2_fiterror = float(np.sqrt(pcov[1][1]))

            segment_results = {}
            if cut_point:
                if min(cut_point) < np.min(noise_freq_all):
                    raise ValueError(
                        f"Cut point is too low. The minimum frequency is {np.min(noise_freq_all)}"
                    )
                if max(cut_point) > np.max(noise_freq_all):
                    raise ValueError(
                        f"Cut point is too high. The maximum frequency is {np.max(noise_freq_all)}"
                    )

                sorted_cuts = sorted(cut_point)
                boundaries = (
                    [np.min(noise_freq_all)]
                    + sorted_cuts
                    + [np.max(noise_freq_all)]
                )

                for i in range(len(boundaries) - 1):
                    f_start, f_end = boundaries[i], boundaries[i + 1]
                    mask = (noise_freq_all >= f_start) & (noise_freq_all <= f_end)
                    popt_seg, _, pcov_seg = _compute_segment(mask)
                    label = f"{f_start:.2e}-{f_end:.2e} Hz"
                    segment_results[label] = {
                        'popt': np.array(popt_seg, copy=True),
                        'pcov': np.array(pcov_seg, copy=True),
                    }

            diagnostics = {
                'tphi1': float(popt[0]),
                'tphi1_fiterror': float(np.sqrt(pcov[0][0])),
                'fit_error': tphi2_fiterror,
                'segments': segment_results,
            }
            result = self._build_tphi2_result(
                value=tphi2,
                method='fit',
                experiment=experiment,
                fit_diagnostics=diagnostics,
                metadata=result_metadata,
            )
            plot_data = {
                'dephase': np.array(dephase, copy=True),
                'popt': np.array(popt, copy=True),
                'fitted_dephase': np.asarray(fit_func(delay_list, *popt)),
                'tphi2': tphi2,
                'tphi2_fiterror': tphi2_fiterror,
                'segments': segment_results,
            }
            return result, plot_data

        if method == 'cal':
            if not self.noise_type.startswith('1f'):
                raise ValueError("Analytical 'cal' method only works for 1/f type noise.")

            tphi2 = self.z_analyzer.calculate_tphi2_cal(
                noise_output=noise_output,
                sensitivity_factor=sensitivity_factor,
                experiment=experiment,
                delay_list=delay_list,
            )
            result = self._build_tphi2_result(
                value=tphi2,
                method='cal',
                experiment=experiment,
                metadata=result_metadata,
            )
            return result, None

        raise ValueError(f"Method {method} not supported.")

    def cal_tphi2(
        self,
        method: str = 'fit',
        experiment: str = 'Ramsey',
        delay_list: np.ndarray = np.linspace(10, 10e3, 100) * 1e-9,
        *,
        sensitivity: Optional[float] = None,
        N: int = 100,
        len_pi: float = 100e-9,
        idle_freq: Optional[float] = None,
        p0: Optional[List[float]] = None,
        bounds: Tuple = None,
        cut_point: List[float] = [],
        is_print: bool = True,
        is_plot: bool = True,
        plot_title: str = 'Global Dephasing',
        fit_mode: Literal['both', 'gauss'] = 'both',
        integration_method: str = "continuous",
    ) -> TphiResult:
        """
        Calculate Tphi2 (pure dephasing time), typically dominated by 1/f noise.

        Allows filtering the noise power spectral density (PSD) via cut_point
        to analyze contributions from specific frequency bands.

        Args:
            method (str): Calculation method, 'fit' for simulation fitting or 'cal' for analytical formula.
            experiment (str): Experiment type, 'Ramsey' or 'SpinEcho'.
            delay_list (np.ndarray): Array of delay times in seconds.
            N (int): Number of pulses (for CPMG/Echo), default is 100 (if applicable).
            len_pi (float): Length of pi pulse in seconds.
            idle_freq (float): Idle frequency point. If None, uses current operating point.
            p0 (List[float]): Initial guess for fitting parameters.
                            Format: [T1, Tphi, scale, offset]. Default is None (sets internal default).
            bounds (Tuple): Bounds for curve fitting (lower_bound, upper_bound).
            cut_point (List[float]): Frequency range [min_freq, max_freq] to slice the PSD.
                                    If empty, uses full spectrum.
            is_print (bool): Whether to print the result.
            is_plot (bool): Whether to plot the decay curve (only for 'fit' method).
            integration_method (str): PSD integration method for fit mode.
                                    'continuous' is the default; 'discrete' preserves legacy behavior.

        Returns:
            TphiResult: The calculated or fitted Tphi2 value in seconds.
        """
        sens = (
            self.get_sensitivity_at_idle(idle_freq)
            if sensitivity is None
            else sensitivity
        )
        sensitivity_factor = sens * self.couple_term
        noise_output = self.noise.output_stage

        if method == 'cal' and cut_point:
            warnings.warn(
                "'cal' method usually assumes full 1/f spectrum. 'cut_point' is ignored in analytical mode.",
                RuntimeWarning,
                stacklevel=2,
            )

        result, plot_data = self._calculate_tphi2_from_noise_output(
            noise_output=noise_output,
            sensitivity_factor=sensitivity_factor,
            method=method,
            experiment=experiment,
            delay_list=delay_list,
            N=N,
            len_pi=len_pi,
            p0=p0,
            bounds=bounds,
            cut_point=cut_point,
            fit_mode=fit_mode,
            integration_method=integration_method,
        )

        self.tphi2 = result.value
        if plot_data is not None:
            self.dephase = plot_data['dephase']
            self.tphi2_fiterror = plot_data['tphi2_fiterror']
            if is_plot:
                plot_z_tphi2_fit(
                    delay_list=delay_list,
                    dephase=self.dephase,
                    popt=plot_data['popt'],
                    fitted_dephase=plot_data['fitted_dephase'],
                    tphi2=self.tphi2,
                    tphi2_fiterror=self.tphi2_fiterror,
                    experiment=experiment,
                    plot_title=plot_title,
                    segment_results=plot_data['segments'],
                )

        if is_print:
            self._emit_report(
                format_z_tphi2_report(
                    method=method,
                    experiment=experiment,
                    idle_freq=idle_freq,
                    sensitivity_factor=sensitivity_factor,
                    noise_output=noise_output,
                    tphi2=result.value,
                    fit_diagnostics=result.fit_diagnostics if method == 'fit' else None,
                ),
                is_print=True,
            )
        return result

    @staticmethod
    def _normalize_multipsd_inputs(
        psd_list: Sequence[np.ndarray],
        psd_freq_list: Sequence[np.ndarray],
        labels: Optional[Sequence[str]],
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:
        psds = list(psd_list)
        frequencies = list(psd_freq_list)
        if not psds:
            raise ValueError('psd_list must contain at least one PSD.')
        if len(psds) != len(frequencies):
            raise ValueError(
                'psd_list and psd_freq_list must contain the same number of entries.'
            )

        if labels is None:
            resolved_labels = [f'PSD {index + 1}' for index in range(len(psds))]
        else:
            if isinstance(labels, str):
                raise TypeError('labels must be a sequence of strings, not one string.')
            resolved_labels = list(labels)
            if len(resolved_labels) != len(psds):
                raise ValueError(
                    'labels must contain one label for each PSD.'
                )

        if any(
            not isinstance(label, str) or not label.strip()
            for label in resolved_labels
        ):
            raise ValueError('Each PSD label must be a non-empty string.')
        if len(set(resolved_labels)) != len(resolved_labels):
            raise ValueError('PSD labels must be unique.')

        normalized_psds = []
        normalized_frequencies = []
        for index, (frequency, psd) in enumerate(zip(frequencies, psds)):
            frequency_array = np.asarray(frequency, dtype=float)
            psd_array = np.asarray(psd, dtype=float)
            entry_name = resolved_labels[index]
            if frequency_array.ndim != 1 or psd_array.ndim != 1:
                raise ValueError(
                    f"PSD entry '{entry_name}' must use one-dimensional frequency and PSD arrays."
                )
            if len(frequency_array) != len(psd_array):
                raise ValueError(
                    f"PSD entry '{entry_name}' has mismatched frequency and PSD lengths."
                )
            if len(frequency_array) < 2:
                raise ValueError(f"PSD entry '{entry_name}' must contain at least two points.")
            if not np.all(np.isfinite(frequency_array)) or not np.all(
                np.isfinite(psd_array)
            ):
                raise ValueError(f"PSD entry '{entry_name}' contains non-finite values.")
            frequency_steps = np.diff(frequency_array)
            is_strictly_monotonic = np.all(frequency_steps > 0) or np.all(
                frequency_steps < 0
            )
            if np.any(frequency_array <= 0) or not is_strictly_monotonic:
                raise ValueError(
                    f"PSD entry '{entry_name}' frequencies must be positive and strictly monotonic."
                )
            if np.any(psd_array < 0):
                raise ValueError(f"PSD entry '{entry_name}' contains negative PSD values.")
            normalized_frequencies.append(frequency_array)
            normalized_psds.append(psd_array)

        return normalized_psds, normalized_frequencies, resolved_labels

    def cal_tphi_multipsd(
        self,
        psd_list: Sequence[np.ndarray],
        psd_freq_list: Sequence[np.ndarray],
        *,
        labels: Optional[Sequence[str]] = None,
        plot_title: str = 'Multi-PSD Dephasing',
        method: str = 'fit',
        experiment: str = 'Ramsey',
        delay_list: np.ndarray = np.linspace(10, 10e3, 100) * 1e-9,
        sensitivity: Optional[float] = None,
        N: int = 100,
        len_pi: float = 100e-9,
        idle_freq: Optional[float] = None,
        p0: Optional[List[float]] = None,
        bounds: Tuple = None,
        cut_point: Optional[Sequence[float]] = None,
        is_print: bool = True,
        is_plot: bool = True,
        fit_mode: Literal['both', 'gauss'] = 'both',
        integration_method: str = 'continuous',
    ) -> dict[str, TphiResult]:
        """Calculate Tphi2 for several PSDs using one qubit configuration.

        Each PSD is propagated through a temporary electronic-noise pipeline.
        The current instance PSD, noise pipeline, and scalar Tphi2 attributes are
        left unchanged. Fit-mode decay curves are rendered in one comparison
        plot when ``is_plot`` is true.
        """
        if not self.is_spectral:
            raise ValueError('cal_tphi_multipsd requires is_spectral=True.')

        normalized_psds, normalized_frequencies, resolved_labels = (
            self._normalize_multipsd_inputs(psd_list, psd_freq_list, labels)
        )
        cut_points = tuple(cut_point) if cut_point is not None else ()
        if method == 'cal' and cut_points:
            warnings.warn(
                "'cal' method usually assumes full 1/f spectrum. 'cut_point' is ignored in analytical mode.",
                RuntimeWarning,
                stacklevel=2,
            )

        sens = (
            self.get_sensitivity_at_idle(idle_freq)
            if sensitivity is None
            else sensitivity
        )
        sensitivity_factor = sens * self.couple_term
        results = {}
        plot_series = {}

        for index, (label, frequency, psd) in enumerate(
            zip(resolved_labels, normalized_frequencies, normalized_psds)
        ):
            noise = self._build_noise_for_psd(
                frequency,
                psd,
                is_print=False,
            )
            noise_output = noise.output_stage
            result, plot_data = self._calculate_tphi2_from_noise_output(
                noise_output=noise_output,
                sensitivity_factor=sensitivity_factor,
                method=method,
                experiment=experiment,
                delay_list=delay_list,
                N=N,
                len_pi=len_pi,
                p0=p0,
                bounds=bounds,
                cut_point=cut_points,
                fit_mode=fit_mode,
                integration_method=integration_method,
                result_metadata={'label': label, 'psd_index': index},
            )
            results[label] = result
            if plot_data is not None:
                plot_series[label] = plot_data

            if is_print:
                self._emit_report((f'PSD: {label}',), is_print=True)
                self._emit_report(
                    format_z_tphi2_report(
                        method=method,
                        experiment=experiment,
                        idle_freq=idle_freq,
                        sensitivity_factor=sensitivity_factor,
                        noise_output=noise_output,
                        tphi2=result.value,
                        fit_diagnostics=(
                            result.fit_diagnostics if method == 'fit' else None
                        ),
                    ),
                    is_print=True,
                )

        if is_plot and plot_series:
            plot_z_tphi2_multipsd_fit(
                delay_list=delay_list,
                series=plot_series,
                experiment=experiment,
                plot_title=plot_title,
            )

        return results


class XYNoiseDecoherence(Decoherence):
    """
    Transverse (XY) noise decoherence handler.
    
    Physical Scenario:
        - XY control line noise couples to qubit via capacitance/inductance
        - Primarily affects relaxation time T1 (energy decay)
        - Also calculates thermal excitation probability (from environment temperature)
    
    Parameters:
        psd_freq (np.ndarray): Noise frequency array [Hz] (required)
        psd_S (np.ndarray): Noise power spectral density [1/Hz] (required)
        couple_term (float): XY drive/control-line coupling coefficient, default 0.65e-12.
            The default `drive_couple_type='induc'` interprets this as mutual
            inductance [H] between the XY control line and qubit.
        drive_couple_type (str): How to interpret `couple_term` for XY coupling,
            default 'induc'. Supported values follow the drive-line helper:
            'induc'/'ind', 'capac'/'cap', 'ind+cap', and 'cap+ind'.
        include_drive_loss (bool): Deprecated compatibility flag. A single
            thermal port always includes its spontaneous emission exactly
            once; False only emits a warning and does not remove the vacuum
            rate. Use ``t1_noise`` for the stimulated contribution alone.
        line_impedance_ohm (float): Load impedance of the XY circuit used by
            the circuit decay-rate helper, default 50 Ohm.
        couple_type (str): Fixed to 'xy' (auto-set, do not provide)
        noise_type (str): Noise type, default '1f' ('1f' | 'white' | 'constant')
        noise_prop (str): Noise propagation mode, default 'single'
        T_setup (np.ndarray): Temperature setup [K], default [290, 45, 3.5, 0.9, 0.1, 0.01]
        attenuation_setup (np.ndarray): Attenuation setup [dB], default [10, 3, 10, 10, 0, 0]
        qubit_freq (float): Qubit frequency [Hz], default 5e9
        qubit_freq_max (float): Maximum qubit frequency [Hz], default equals qubit_freq
        qubit_anharm (float): Anharmonicity [Hz], default -250e6
        qubit_type (str): Qubit type, default 'Transmon'
        energy_trunc_level (int): Energy truncation level, default 12
        is_spectral (bool): Whether to use spectral analysis, default True
    
    Key Methods:
        cal_t1() -> T1Result
            Calculate T1 relaxation time [s] limited by XY noise
            Based on Fermi's golden rule, considering absorption and emission processes

        cal_thermal_exitation(T1) -> (float, float)
            Calculate thermal excitation probability
            - T1: Actual measured T1 time [μs] for more accurate calculation
            - Returns: (total thermal excitation probability, XY-only thermal excitation probability)
            
        cal_xy_current_voltage(phi_fraction, is_print) -> dict
            Calculate XY control line current and voltage at chip and room temperature ends
            - phi_fraction: Flux bias as fraction of Phi0, default 0.010/(4*pi) for XY control
            - Returns dictionary with all calculated values
    
    Example Usage:
        ```python
        xy_noise = XYNoiseDecoherence(
            psd_freq=freq_array,                      # Noise frequency array [Hz]
            psd_S=psd_array,                          # Noise PSD [1/Hz]
            couple_term=0.65e-12,                     # Coupling coefficient [H]
            qubit_freq=5e9,                           # Qubit frequency [Hz]
            qubit_anharm=-250e6,                      # Anharmonicity [Hz]
            attenuation_setup=np.array([14.42, 3.27, 21.23, 3.47, 0.30, 19.21]),
        )
        t1_result = xy_noise.cal_t1()
        p_thermal, p_thermal_xy = xy_noise.cal_thermal_exitation(T1=50)
        
        # Calculate XY control line current/voltage
        xy_results = xy_noise.cal_xy_current_voltage()
        ```
    """
    def __init__(
        self,
        *args,
        couple_term: float = 0.65e-12,
        drive_couple_type: str = 'induc',
        include_drive_loss: bool = True,
        line_impedance_ohm: float = 50.0,
        xy_analyzer_builder: Optional[Callable[..., object]] = None,
        **kwargs,
    ):
        couple_type='xy'
        self.drive_couple_type = drive_couple_type
        self.include_drive_loss = bool(include_drive_loss)
        self.line_impedance_ohm = line_impedance_ohm
        self._xy_analyzer_builder = xy_analyzer_builder or XYRelaxationAnalyzer
        super().__init__(*args, couple_term=couple_term, couple_type=couple_type, **kwargs)
        self.xy_analyzer = self._build_xy_analyzer()

    def _build_xy_analyzer(self):
        return self._xy_analyzer_builder(couple_term=self.couple_term)

    def _build_t1_result(
        self,
        *,
        value: float,
        fit_diagnostics: Optional[dict[str, object]] = None,
    ) -> T1Result:
        diagnostics = {}
        if fit_diagnostics is not None:
            diagnostics.update(fit_diagnostics)

        return T1Result(
            value=value,
            metadata={
                'method': 'cal',
                'source': 'xy-control',
            },
            fit_diagnostics=diagnostics,
        )

    def cal_t1(self, is_print: bool = True) -> T1Result:
        """Calculate XY-control-limited relaxation as a seconds-facing result.

        Args:
            is_print: Whether to emit the formatted XY relaxation report.

        Returns:
            T1Result: Structured relaxation result in seconds. `value` matches
                the compatibility attribute `self.T1`, while `fit_diagnostics`
                exposes the rates in `1/s`. The single-port rates satisfy
                `gamma_down - gamma_up = gamma_drive` and
                `gamma_down_noise = gamma_up`. `t1_noise` contains only the
                stimulated contribution; `t1_drive` is the zero-temperature
                limit.
        """
        analysis = self.xy_analyzer.calculate_t1(
            noise_output=self.noise.output_stage,
            qubit_freq=self.qubit_freq,
            Ej=self.qubit.Ej[0,0],
            Ec=self.qubit.Ec[0,0],
            drive_couple_type=self.drive_couple_type,
            include_drive_loss=self.include_drive_loss,
            line_impedance_ohm=self.line_impedance_ohm,
        )
        self.Gamma_up = analysis['gamma_up']
        self.Gamma_down_noise = analysis.get('gamma_down_noise', analysis['gamma_down'])
        self.Gamma_drive = analysis.get('gamma_drive', 0.0)
        self.Gamma_down = analysis['gamma_down']
        self.T1_noise = analysis.get('t1_noise', analysis['t1'])
        self.T1_drive = analysis.get('t1_drive', np.inf)
        self.T1 = analysis['t1']
        result = self._build_t1_result(
            value=self.T1,
            fit_diagnostics={
                'gamma_up': float(self.Gamma_up),
                'gamma_down_noise': float(self.Gamma_down_noise),
                'gamma_drive': float(self.Gamma_drive),
                'gamma_down': float(self.Gamma_down),
                't1_noise': float(self.T1_noise),
                't1_drive': float(self.T1_drive),
                't1_total': float(self.T1),
                'drive_couple_type': self.drive_couple_type,
                'include_drive_loss': analysis.get(
                    'include_drive_loss',
                    self.include_drive_loss,
                ),
            },
        )
        if is_print:
            self._emit_report(
                format_xy_t1_report(
                    qubit_freq=self.qubit_freq,
                    noise_output=self.noise.output_stage,
                    gamma_up=self.Gamma_up,
                    gamma_down_noise=self.Gamma_down_noise,
                    gamma_drive=self.Gamma_drive,
                    gamma_down=self.Gamma_down,
                    t1_noise=self.T1_noise,
                    t1_drive=self.T1_drive,
                    t1=self.T1,
                ),
                is_print=True,
            )
        return result

    def cal_thermal_exitation(self, T1: float = None, is_print: bool = True) -> Tuple[float, float]:
        """
        Calculate total and XY-only thermal excitation probabilities.

        Args:
            T1: Optional measured population-relaxation time in microseconds (`us`),
                with 1/T1 = Gamma_up + Gamma_down_total. When
                put `None`, the calculation falls back to the XY-only rates derived by `cal_t1()`.
            is_print: Whether to emit the formatted thermal-excitation report.

        Returns:
            Tuple[float, float]: `(total_probability, xy_only_probability)`.
                The returned values are unitless probabilities and are also
                stored on `self.thermal_exitation` and
                `self.thermal_exitation_onlyxy` for compatibility.
        """
        if not hasattr(self, 'Gamma_up'):
            try:
                self.cal_t1(is_print=is_print)
            except Exception as exception:
                warnings.warn(
                    f"Auto-calculation of T1 failed: {exception}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return 0.0, 0.0
        thermal_excitation = self.xy_analyzer.calculate_thermal_excitation(
            gamma_up=self.Gamma_up,
            gamma_down=self.Gamma_down,
            t1_us=T1,
        )

        self.thermal_exitation, self.thermal_exitation_onlyxy = thermal_excitation
        if is_print:
            self._emit_report(
                format_xy_thermal_excitation_report(
                    measured_t1_us=T1,
                    thermal_excitation=self.thermal_exitation,
                    thermal_excitation_onlyxy=self.thermal_exitation_onlyxy,
                ),
                is_print=True,
            )

        return self.thermal_exitation, self.thermal_exitation_onlyxy

    def cal_xy_current_voltage(
        self,
        phi_fraction: float = 0.010 / (4 * np.pi),
        is_print: bool = True,
    ) -> XYCurrentVoltageResult:
        """Calculate the stable XY control-line current/voltage mapping.

        Args:
            phi_fraction: Fraction of `Phi0` used for the XY flux drive. The
                default `0.010 / (4 * pi)` matches the historical script-level
                `0.010*Phi0/2/pi/2` convention.
            is_print: Whether to emit the formatted display report.

        Returns:
            XYCurrentVoltageResult: Public mapping with `phi_bias` in Wb,
            chip-end current in `uA`, chip-end voltage in `uV`, chip-end power in
            `dBm`, total attenuation in `dB`, room-end current in `mA`,
            room-end voltage in `mV`, and room-end power in `dBm`.
        """
        results = self.xy_analyzer.calculate_xy_current_voltage(
            phi_fraction=phi_fraction,
            attenuation_setup=self.attenuation_setup,
        )

        self._emit_report(
            format_xy_current_voltage_report(phi_fraction=phi_fraction, results=results),
            is_print=is_print,
        )

        return results


class RNoiseDecoherence(Decoherence):
    """
    Resonator (R) induced decoherence handler (photon shot noise).
    
    Physical Scenario:
        - Thermal photons in readout cavity affect qubit frequency via dispersive coupling
        - Primarily affects dephasing time Tphi (photon number fluctuation → frequency fluctuation)
        - Suitable for analyzing readout cavity design impact on coherence time
    
    Parameters:
        psd_freq (np.ndarray): Noise frequency array [Hz] (required)
        psd_S (np.ndarray): Noise power spectral density [1/Hz] (required)
        couple_term (float): Dispersive shift chi [Hz], default 1e6 (required)
            Physical meaning: Qubit frequency shift per photon
        kappa (float): Cavity linewidth [Hz], default 6e6.
        couple_type (str): Fixed to 'r' (auto-set, do not provide)
        noise_type (str): Noise type, default '1f' ('1f' | 'white' | 'constant')
        noise_prop (str): Noise propagation mode, default 'single'
        T_setup (np.ndarray): Temperature setup [K], default [290, 45, 3.5, 0.9, 0.1, 0.01]
        attenuation_setup (np.ndarray): Attenuation setup [dB], default [10, 3, 10, 10, 0, 0]
        read_freq (float): Readout frequency [Hz]. When omitted, a scalar or
            singleton `psd_freq` is used as `self.read_freq`; multi-point
            `psd_freq` falls back to 6.5 GHz.
        qubit_freq (float): Qubit frequency [Hz], default 5e9
        qubit_freq_max (float): Maximum qubit frequency [Hz], default equals qubit_freq
        qubit_anharm (float): Anharmonicity [Hz], default -250e6
        qubit_type (str): Qubit type, default 'Transmon'
        energy_trunc_level (int): Energy truncation level, default 12
        is_spectral (bool): Whether to use spectral analysis, default True
    
    Key Methods:
        cal_readcavity_psd(kappa, chi, noise_freq) -> np.ndarray
            Calculate effective frequency noise PSD induced by cavity
            
        cal_read_dephase(kappa, chi, experiment, delay_list, N, len_pi) -> np.ndarray
            Calculate dephasing decay curve P(t)
            
        cal_read_tphi(kappa, method, chi, experiment, delay_list, is_plot, is_print) -> TphiResult
            Calculate Tphi [s] limited by readout cavity noise
            - kappa: Cavity linewidth [Hz] (required for calculation)
            - chi: Dispersive shift [Hz], defaults to couple_term
            - method: 'cal' (analytical) or 'fit' (numerical fitting)
            - experiment: 'Ramsey' | 'SpinEcho' | 'CPMG'

    Example Usage:
        ```python
        r_noise = RNoiseDecoherence(
            psd_freq=freq_array,          # Noise frequency array [Hz]
            psd_S=psd_array,              # Noise PSD [1/Hz]
            couple_term=1e6,              # Dispersive shift chi [Hz]
            qubit_freq=5e9,               # Qubit frequency [Hz]
            qubit_anharm=-250e6,          # Anharmonicity [Hz]
        )
        tphi_result = r_noise.cal_read_tphi(
            kappa=5e6,                    # Cavity linewidth [Hz]
            experiment='Ramsey',
            is_plot=True
        )
        ```
    """
    def __init__(
        self,
        *args,
        couple_term: float = 1e6,
        kappa: float = 6e6,
        read_freq: float = None,
        r_analyzer_builder: Optional[Callable[..., object]] = None,
        **kwargs,
    ):
        couple_type='r'
        self.chi = couple_term
        self.kappa = kappa
        self._r_analyzer_builder = r_analyzer_builder or ReadoutCavityAnalyzer
        super().__init__(*args, couple_term=couple_term, couple_type=couple_type, **kwargs)
        if read_freq is None:
            psd_freq_values = np.asarray(self.psd_freq, dtype=float).ravel()
            read_freq = float(psd_freq_values[0]) if psd_freq_values.size == 1 else 6.5e9
        self.read_freq = float(read_freq)
        if not np.isfinite(self.read_freq) or self.read_freq <= 0:
            raise ValueError("read_freq must be a positive finite frequency in Hz.")
        self.r_analyzer = self._build_r_analyzer()
        self.n_bar = self.cal_nbar(is_print=self._default_is_print)

    def _build_r_analyzer(self):
        return self._r_analyzer_builder(couple_term=self.couple_term)

    def cal_nbar(
        self,
        kappa: float = None,
        chi: float = None,
        read_freq: float = None,
        is_print: bool = True,
        heat_temperature_k: Optional[float] = None,
    ) -> float:
        """
        Calculate the photon number n_bar in the readout cavity.
        
        Args:
            kappa (float): Cavity linewidth [rad/s] (required)
            chi (float): Dispersive shift [rad/s] (required)
            read_freq (float): Optional readout frequency [Hz]. When omitted,
                `self.read_freq` is used.
            heat_temperature_k (float, optional): Additional heat-source
                temperature combined with the chain PSD by equal-weight
                spectral averaging.
        
        Returns:
            float: The photon number n_bar in the readout cavity.
        """
        if kappa is None:
            kappa = self.kappa
        if chi is None:
            chi = self.chi
        if read_freq is None:
            read_freq = self.read_freq
        else:
            read_freq = float(read_freq)
            if not np.isfinite(read_freq) or read_freq <= 0:
                raise ValueError("read_freq must be a positive finite frequency in Hz.")
            self.read_freq = read_freq

        nbar_kwargs = {
            'noise_output': self.noise.output_stage,
            'read_freq': read_freq,
        }
        if heat_temperature_k is not None:
            nbar_kwargs['heat_temperature_k'] = heat_temperature_k
        self.n_bar = self.r_analyzer.calculate_nbar(**nbar_kwargs)
        if is_print:
            self._emit_report(
                format_readout_nbar_report(
                    read_freq=read_freq,
                    noise_output=self.noise.output_stage,
                    n_bar=self.n_bar,
                ),
                is_print=True,
            )
        return self.n_bar

    def cal_room_noise_floor(
        self,
        measured_output_temperature: float = None,
        *,
        measured_nbar: float = None,
        read_freq: float = None,
        T_setup: np.ndarray = None,
        attenuation_setup: np.ndarray = None,
        R: float = 50,
        is_print: bool = True,
    ) -> dict[str, object]:
        """Infer the room-temperature input noise floor from output noise.

        The chain inversion mirrors the existing `S_transmission` convention
        used by `ElectronicNoise`, so the internal affine calculation uses
        double-sided current PSD:
        `S_out_double = chain_gain * S_in_double + chain_added_noise_double`.
        Both sides use the matched-load convention of `T2Sii_Double`; the
        transmitted and attenuator-generated zero-point noise are therefore
        retained explicitly.
        The returned room-temperature noise floor is reported in the usual
        single-sided dBm/Hz convention, with explicit double-sided fields kept
        for auditability. Provide exactly one of `measured_output_temperature`
        in K or `measured_nbar` at `read_freq`. When `read_freq` is omitted,
        `self.read_freq` is used.

        Returns:
            dict: Key intermediate values and the inferred room input floor.
        """
        if (measured_output_temperature is None) == (measured_nbar is None):
            raise ValueError(
                "Provide exactly one of measured_output_temperature or measured_nbar."
            )

        if read_freq is None:
            read_freq = self.read_freq
        else:
            read_freq = float(read_freq)
            if not np.isfinite(read_freq) or read_freq <= 0:
                raise ValueError("read_freq must be a positive finite frequency in Hz.")

        resistance = float(R)
        if not np.isfinite(resistance) or resistance <= 0:
            raise ValueError("R must be a positive finite resistance in ohms.")

        temperatures = np.asarray(
            self.T_setup if T_setup is None else T_setup,
            dtype=float,
        ).ravel()
        attenuations_db = np.asarray(
            self.attenuation_setup if attenuation_setup is None else attenuation_setup,
            dtype=float,
        ).ravel()

        if temperatures.size == 0:
            raise ValueError("T_setup must contain at least one stage.")
        if temperatures.size != attenuations_db.size:
            raise ValueError("T_setup and attenuation_setup must have the same length.")
        if not np.all(np.isfinite(temperatures)) or np.any(temperatures < 0):
            raise ValueError("T_setup must contain finite non-negative temperatures.")
        if not np.all(np.isfinite(attenuations_db)) or np.any(attenuations_db < 0):
            raise ValueError("attenuation_setup must contain finite non-negative dB values.")

        if measured_nbar is not None:
            output_nbar = float(measured_nbar)
            if not np.isfinite(output_nbar) or output_nbar < 0:
                raise ValueError("measured_nbar must be finite and non-negative.")
            output_temperature = (
                0.0
                if output_nbar == 0
                else float(nbar2temp(output_nbar, read_freq))
            )
            source = "nbar"
        else:
            output_temperature = float(measured_output_temperature)
            if not np.isfinite(output_temperature) or output_temperature < 0:
                raise ValueError(
                    "measured_output_temperature must be finite and non-negative."
                )
            output_nbar = (
                0.0
                if output_temperature == 0
                else float(temp2nbar(output_temperature, read_freq))
            )
            source = "temperature"

        attenuation_linear = 10 ** (-attenuations_db / 10)
        vacuum = float(T2Sii_Double(0.0, read_freq, R=resistance))
        chain_gain = 1.0
        chain_added_noise = 0.0
        stage_added_noises = []
        stage_added_noises_single = []
        stage_psds = T2Sii_Double(temperatures, read_freq, R=resistance)
        for stage_gain, stage_thermal_noise in zip(attenuation_linear, stage_psds):
            chain_added_noise = (
                stage_gain * chain_added_noise
                + (1 - stage_gain) * stage_thermal_noise
            )
            chain_gain *= stage_gain
            stage_added_noises.append(chain_added_noise)
            # Only the fraction replaced by the attenuators is added noise.
            stage_added_noises_single.append(
                2 * chain_added_noise - (1 - chain_gain) * vacuum
            )

        output_psd = float(T2Sii_Double(output_temperature, read_freq, R=resistance))
        floor_psd = chain_added_noise + chain_gain * vacuum
        model_floor_temperature = float(
            Sii2T_Double(floor_psd, read_freq, R=resistance)
        )
        if output_psd < floor_psd and not np.isclose(
            output_psd,
            floor_psd,
            rtol=1e-12,
            atol=0.0,
        ):
            raise ValueError(
                "measured output noise is below the configured chain thermal floor: "
                f"measured {output_temperature:.6g} K, "
                f"chain floor {model_floor_temperature:.6g} K."
            )

        if chain_gain <= 0:
            raise ValueError("Total attenuation underflowed to zero; cannot invert chain.")

        input_psd = vacuum + max(0.0, output_psd - floor_psd) / chain_gain
        output_psd_single = max(
            0.0,
            float(Sii_D2S(output_psd, read_freq, R=resistance)),
        )
        input_psd_single = max(
            0.0,
            float(Sii_D2S(input_psd, read_freq, R=resistance)),
        )
        chain_added_noise_single = stage_added_noises_single[-1]
        input_temperature = float(
            Sii2T_Double(input_psd, read_freq, R=resistance)
        )
        input_noise_floor_double_dbm = (
            -np.inf
            if input_psd == 0
            else float(Sii_A2dBm(input_psd, R=resistance))
        )
        input_noise_floor_single_dbm = (
            -np.inf
            if input_psd_single == 0
            else float(Sii_A2dBm(input_psd_single, R=resistance))
        )
        result = {
            "source": source,
            "internal_psd_convention": "double-sided current PSD",
            "room_noise_floor_convention": "single-sided current PSD",
            "read_freq_Hz": read_freq,
            "output_nbar": output_nbar,
            "output_noise_temperature_K": output_temperature,
            "output_psd_double_A2_per_Hz": output_psd,
            "output_psd_single_A2_per_Hz": output_psd_single,
            "input_psd_double_A2_per_Hz": input_psd,
            "input_psd_single_A2_per_Hz": input_psd_single,
            "input_noise_temperature_K": input_temperature,
            "input_noise_floor_dBm_per_Hz": input_noise_floor_single_dbm,
            "input_noise_floor_single_dBm_per_Hz": input_noise_floor_single_dbm,
            "input_noise_floor_double_dBm_per_Hz": input_noise_floor_double_dbm,
            "chain_gain_linear": chain_gain,
            "total_attenuation_dB": float(np.sum(attenuations_db)),
            "chain_added_noise_psd_double_A2_per_Hz": chain_added_noise,
            "chain_added_noise_psd_single_A2_per_Hz": chain_added_noise_single,
            "chain_floor_temperature_K": model_floor_temperature,
            "stage_added_noise_psd_double_A2_per_Hz": tuple(stage_added_noises),
            "stage_added_noise_psd_single_A2_per_Hz": tuple(stage_added_noises_single),
        }
        self.room_noise_floor_result = result

        if is_print:
            self._emit_report(
                (
                    "--- Readout Room Noise Floor Inference ---",
                    f"Input source: {source}, readout frequency: {read_freq:.6e} Hz",
                    f"Measured output: T = {output_temperature:.6e} K, nbar = {output_nbar:.6e}",
                    f"Chain attenuation: {result['total_attenuation_dB']:.2f} dB, gain = {chain_gain:.6e}",
                    f"Chain thermal floor: {model_floor_temperature:.6e} K",
                    f"Room input temperature: {input_temperature:.6e} K",
                    f"Room input noise floor (single-sided): {input_noise_floor_single_dbm:.3f} dBm/Hz",
                    f"Room input noise floor (double-sided): {input_noise_floor_double_dbm:.3f} dBm/Hz",
                ),
                is_print=True,
            )

        return result

    def cal_readcavity_psd(self, kappa: float = None, chi: float = None, noise_freq: np.ndarray = None) -> np.ndarray:
        """
        Calculate single-sided PSD of effective qubit frequency noise induced by thermal photons.
        
        Args:
            kappa (float): Cavity linewidth [rad/s] (required)
            chi (float, optional): Dispersive shift [rad/s], defaults to couple_term*2*pi
            noise_freq (np.ndarray, optional): Noise frequency array [Hz], default log-spaced from 10^-2 to 2*kappa
        
        Returns:
            np.ndarray: The single-sided PSD of effective qubit frequency noise [omega^2/Hz].
        """
        if chi is None:
            chi = self.couple_term*2*pi
        if kappa is None:
            kappa = self.kappa*2*pi

        self.psd_read = self.r_analyzer.calculate_readcavity_psd(
            n_bar=self.n_bar,
            kappa=kappa,
            chi=chi,
            noise_freq=noise_freq,
        )
        return self.psd_read

    @staticmethod
    def _cal_CPMG_integral(tau: np.ndarray, N: int, kappa: float, len_pi: float) -> float:
        return ReadoutCavityAnalyzer.calculate_cpmg_integral(
            tau=tau,
            N=N,
            kappa=kappa,
            len_pi=len_pi,
        )
    
    def cal_read_dephase(self, kappa: float = None, chi: float = None, experiment: str = 'Ramsey', delay_list: np.ndarray = np.linspace(10, 10e3, 100)*1e-9, N: int = 100, len_pi: float = 100e-9) -> float:
        """
        Calculate dephasing time Tphi limited by readout cavity thermal photons.
        
        Args:
            kappa (float): Cavity linewidth [rad/s] (required)
            chi (float, optional): Dispersive shift [rad/s], defaults to couple_term*2*pi
            experiment (str, optional): The experiment type. Defaults to 'Ramsey'.
            delay_list (np.ndarray, optional): Delay time array [s], default linspace from 10 to 10e3
            N (int, optional): Number of pulse blocks for CPMG, default 100
            len_pi (float, optional): Finite width of each pulse [s], default 100e-9
        
        Returns:
            np.ndarray: The dephasing probability array P1.
        
        """
        if chi is None:
            chi = self.couple_term*2*pi
        if kappa is None:
            kappa = self.kappa*2*pi

        return self.r_analyzer.calculate_read_dephase(
            n_bar=self.n_bar,
            kappa=kappa,
            chi=chi,
            experiment=experiment,
            delay_list=delay_list,
            N=N,
            len_pi=len_pi,
        )

    def _build_read_tphi_result(
        self,
        *,
        value: float,
        method: str,
        experiment: str,
        fit_diagnostics: Optional[dict[str, object]] = None,
    ) -> TphiResult:
        diagnostics = {}
        if fit_diagnostics is not None:
            diagnostics.update(fit_diagnostics)

        return TphiResult(
            value=value,
            metadata={
                'method': method,
                'experiment': experiment,
                'source': 'readout-cavity',
            },
            fit_diagnostics=diagnostics,
        )

    def cal_read_tphi(self, kappa: float = None, method: str = 'cal', chi: float = None,
                      read_freq: float = None, noise_freq: np.ndarray = None,
                      experiment: str = 'Ramsey', 
                      delay_list: np.ndarray = np.linspace(10, 10e3, 100)*1e-9, 
                      N: int = 100, len_pi: float = 100e-9,
                      p0: Optional[np.ndarray] = [100e-6, 3e-6, 1., 0.],bounds=([0, 0, 0, -1], [np.inf, np.inf, 2, 1]), is_plot: bool = True, is_print: bool = True,
                      heat_temperature_k: Optional[float] = None) -> TphiResult:
        """
        Calculate dephasing time Tphi limited by readout cavity thermal photons.
        
        Args:
            kappa (float): The noise characteristic frequency (or decay rate) in [Hz].
            method (str, optional): The method to use for calculation. Defaults to 'cal'.
            chi (float, optional): The dispersive shift in [Hz]. Defaults to None.
            read_freq (float, optional): Optional readout frequency [Hz]. When
                omitted, `self.read_freq` is used. Providing a value refreshes
                `self.n_bar` for that frequency before calculating Tphi.
            noise_freq (np.ndarray, optional): The noise frequency array. Defaults to None.
            experiment (str, optional): The experiment type. Defaults to 'Ramsey'.
            delay_list (np.ndarray, optional): The delay list array. Defaults to np.linspace(10, 10e3, 100)*1e-9.
            N (int, optional): The number of pulse blocks (or pulses). Defaults to 100.
            len_pi (float, optional): The finite width of each pulse. Defaults to 100e-9.
            p0 (Optional[np.ndarray], optional): The initial guess for fitting. Defaults to [100e-6, 3e-6, 1., 0.].
            bounds (tuple, optional): The bounds for fitting. Defaults to ([0, 0, 0, -1], [np.inf, np.inf, 2, 1]).
            is_plot (bool, optional): Whether to plot the results. Defaults to True.
            is_print (bool, optional): Whether to print the results. Defaults to True.
            heat_temperature_k (float, optional): Additional heat-source
                temperature used to refresh the thermal photon number before
                calculating Tphi.
        
        Returns:
            TphiResult: The calculated dephasing time Tphi in [s].
        """
        
        chi_hz = self.couple_term if chi is None else chi
        kappa_hz = self.kappa if kappa is None else kappa
        chi = chi_hz * 2*pi
        kappa = kappa_hz * 2*pi
        if read_freq is not None or heat_temperature_k is not None:
            nbar_kwargs = {
                'read_freq': read_freq,
                'is_print': False,
            }
            if heat_temperature_k is not None:
                nbar_kwargs['heat_temperature_k'] = heat_temperature_k
            self.cal_nbar(**nbar_kwargs)
        read_freq = self.read_freq

        if method == 'cal':
            self.tphi_rc = self.r_analyzer.calculate_tphi_cal(
                n_bar=self.n_bar,
                kappa=kappa,
                chi=chi,
            )
            result = self._build_read_tphi_result(
                value=self.tphi_rc,
                method='cal',
                experiment=experiment,
            )
            if is_print:
                self._emit_report(
                    format_readout_tphi_report(
                        method='cal',
                        experiment=experiment,
                        read_freq=read_freq,
                        n_bar=self.n_bar,
                        kappa_hz=kappa_hz,
                        chi_hz=chi_hz,
                        tphi=self.tphi_rc,
                    ),
                    is_print=True,
                )
            return result

        elif method == 'fit':
            self.cal_readcavity_psd(kappa=kappa, chi=chi, noise_freq=noise_freq)
            
            p1_list = self.cal_read_dephase(
                kappa=kappa,
                chi=chi,
                experiment=experiment, 
                delay_list=delay_list,
                N=N,
                len_pi=len_pi,
            )
            
            popt, pcov = fit_decay(
                delay_list, 
                p1_list, 
                tphi_decay, 
                p0=p0, 
                bounds=bounds
            )
            self.tphi_rc = popt[0]
            self.tphi2 = popt[1]
            self.dephase = p1_list

            if is_plot:
                plot_read_tphi_fit(
                    delay_list=delay_list,
                    dephase=p1_list,
                    popt=popt,
                )
            diagnostics = {
                'tphi2': float(self.tphi2),
                'fit_error': float(np.sqrt(pcov[0][0])),
                'tphi2_fit_error': float(np.sqrt(pcov[1][1])),
            }
            result = self._build_read_tphi_result(
                value=self.tphi_rc,
                method='fit',
                experiment=experiment,
                fit_diagnostics=diagnostics,
            )
            if is_print:
                self._emit_report(
                    format_readout_tphi_report(
                        method='fit',
                        experiment=experiment,
                        read_freq=read_freq,
                        n_bar=self.n_bar,
                        kappa_hz=kappa_hz,
                        chi_hz=chi_hz,
                        tphi=self.tphi_rc,
                        fit_diagnostics=diagnostics,
                    ),
                    is_print=True,
                )
            return result

        else:
            raise ValueError(f"Method {method} not supported.")
