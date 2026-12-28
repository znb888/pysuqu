"""
Lib for electrical noise model.

Author: Naibin Zhou
since 2025-12-10
"""

import numpy as np
from numpy.typing import NDArray
from scipy.constants import h, hbar, Boltzmann
from typing import NamedTuple as _NamedTuple
from typing import List, Literal, Mapping, Optional, Sequence, Tuple, Union

kb = Boltzmann

PSDUnitMode = Literal[
    "dBm/Hz",
    "W/Hz",
    "V^2/Hz",
    "V/sqrt(Hz)",
    "A^2/Hz",
    "A/sqrt(Hz)",
]
PSDInput = Union[float, Sequence[float], NDArray[np.float64]]
PSDOutput = Union[float, NDArray[np.float64]]

def thermal_photon(
    temperature: float,
    frequency: float,
    return_zero_if_negligible: bool = False
) -> float:
    """
    Calculate thermal photon number using Bose-Einstein distribution

    Args:
        temperature (float): Temperature in kelvin (K)
        frequency (float): Frequency in gigahertz (GHz)
        return_zero_if_negligible (bool): Return 0 when n_th < 1e-6 to avoid floating errors

    Returns:
        float: Thermal photon number (n_th)

    Notes:
        This helper expects temperature in kelvin and converts the supplied
        frequency from GHz to Hz before evaluating the Bose-Einstein formula.

    Mathematical Formulation:
        n_th = 1 / [exp(ħω/(k_B T)) - 1]
        where ω = 2πf (angular frequency)
    """
    omega = 2 * np.pi * frequency * 1e9

    x = hbar * omega / (Boltzmann * temperature)

    if x > 700:
        return 0.0

    n_th = 1.0 / (np.exp(x) - 1.0)

    if return_zero_if_negligible and n_th < 1e-6:
        return 0.0

    return n_th



def excited_population_to_temperature(excited_population, frequency_hz):
    r"""Convert a two-level excited-state probability to temperature in K.

    ``frequency_hz`` is the positive 0-to-1 transition frequency in Hz.
    Inputs can be scalars or broadcastable arrays. The exact population-ratio
    expression is ``h*f / (k_B*log((1-p_e)/p_e))``; it does not use the
    low-excitation approximation ``log(1/p_e)``.

    Zero excited population gives 0 K and equal populations give positive
    infinity. Inverted populations (p_e > 0.5) give a negative effective
    temperature, with the p_e = 1 endpoint approaching zero from below.
    These are population temperatures, not necessarily a physical bath's
    temperature when several relaxation channels contribute.

    Raises:
        ValueError: If probabilities are nonfinite or outside [0, 1], or
            frequencies are nonfinite or nonpositive.

    Returns:
        float or numpy.ndarray: Effective temperature in K.
    """
    population, frequency = np.broadcast_arrays(
        np.asarray(excited_population, dtype=float),
        np.asarray(frequency_hz, dtype=float),
    )
    if np.any(~np.isfinite(population) | (population < 0) | (population > 1)):
        raise ValueError("excited_population must be finite and in [0, 1].")
    if np.any(~np.isfinite(frequency) | (frequency <= 0)):
        raise ValueError("frequency_hz must be finite and positive.")
    with np.errstate(divide='ignore', invalid='ignore'):
        log_ratio = np.log1p(-population) - np.log(population)
        temperature = h * frequency / (Boltzmann * log_ratio)
    temperature = np.where(population == 0.5, np.inf, temperature)
    return float(temperature) if temperature.ndim == 0 else temperature



def nbar2temp(nbar: float, ff: float = 6.7e9) -> float:
    r"""
    Converts average photon number (n_bar) to effective temperature.
    Based on Bose-Einstein statistics.

    Math:
        T = \frac{\hbar \omega}{k_B \ln(1 + 1/\bar{n})}

    Args:
        nbar (float): Average photon number.
        ff (float): Frequency [Hz]. Default 6.7 GHz.

    Returns:
        float: Temperature [K].
    """
    return hbar * 2 * np.pi * ff / kb / np.log(1 + 1 / nbar)



def temp2nbar(
    T: Union[float, np.ndarray],
    ff: Union[float, np.ndarray] = 6.7e9,
) -> Union[float, np.ndarray]:
    r"""Convert temperature [K] to Bose occupation at ``ff`` [Hz]."""
    temperature, frequency = np.broadcast_arrays(
        np.asarray(T, dtype=float), np.asarray(ff, dtype=float)
    )
    if np.any(~np.isfinite(temperature)) or np.any(temperature < 0):
        raise ValueError("Temperature must be finite and non-negative.")
    if np.any(~np.isfinite(frequency)):
        raise ValueError("Frequency must be finite.")
    ratio = np.full(temperature.shape, np.inf)
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        np.divide(
            (h / kb) * np.abs(frequency),
            temperature,
            out=ratio,
            where=temperature != 0,
        )
        occupation = 1.0 / np.expm1(ratio)
    return float(occupation) if occupation.ndim == 0 else occupation


def T2Sii_Double(
    T: Union[float, int, np.ndarray],
    f: Union[float, np.ndarray],
    R: float = 50,
) -> Union[float, np.ndarray]:
    r"""Matched-load two-sided current PSD of a resistor at temperature ``T``.

    This follows the Callen-Welton fluctuation-dissipation relation for the
    current delivered to a matched load ``R`` from a source of the same
    resistance. At signed frequency ``f``:

    .. math::

        S(+f) = \frac{hf}{2R}\left[n_B(f,T) + 1\right], \qquad
        S(-f) = \frac{hf}{2R} n_B(f,T),

    with ``S(+f) + S(-f) = hf/(2R) coth(hf/2kT)``. The single-sided classical
    limit is ``kT/R``, i.e. the available power ``kT`` divided by ``R``.

    This is the convention used by :func:`Sii_A2dBm`, :func:`Sii_D2S`,
    :func:`Sii2T_Double`, and :func:`S_transmission`. It is one quarter of the
    short-circuit current PSD ``S_short(+f) = 2hf/R (n_B + 1)``
    (Clerk et al., Rev. Mod. Phys. 82, 1155 (2010), Appendix D). Do not apply a
    global factor of four here: that would overcount measured dBm/Hz power and
    every attenuator stage. A port explicitly treated as a short (such as the
    inductive XY control line in :class:`XYRelaxationAnalyzer`) gets its
    four-times-larger rate from the circuit formula for that port.

    Unlike the historical implementation, the zero-temperature limit keeps the
    positive-frequency vacuum term and is continuous as ``T -> 0+``:
    ``S(+f, 0) = hf/(2R)`` and ``S(-f, 0) = 0``. At DC the classical limit
    ``kT/(2R)`` is returned.

    Args:
        T: Temperature in kelvin, scalar or broadcastable array.
        f: Signed frequency in hertz, scalar or broadcastable array.
        R: Matched load resistance in ohms.

    Returns:
        Two-sided current PSD in A^2/Hz, with the shape of the broadcast inputs.
    """
    if not np.isfinite(R) or R <= 0:
        raise ValueError("R must be finite and positive.")
    temperature, frequency = np.broadcast_arrays(
        np.asarray(T, dtype=float), np.asarray(f, dtype=float)
    )
    if np.any(~np.isfinite(temperature)) or np.any(temperature < 0):
        raise ValueError("Noise temperature must be finite and non-negative.")
    if np.any(~np.isfinite(frequency)):
        raise ValueError("Frequency must be finite.")

    # Avoid 0 * inf at DC while keeping the hf*n thermal term elsewhere.
    occupation_frequency = np.where(frequency == 0, 1.0, np.abs(frequency))
    occupation = np.asarray(temp2nbar(temperature, occupation_frequency))
    thermal = np.asarray(kb * temperature, dtype=float)
    np.multiply(
        np.abs(h * frequency),
        occupation,
        out=thermal,
        where=frequency != 0,
    )
    vacuum = np.maximum(h * frequency, 0.0)
    result = (thermal + vacuum) / (2 * R)
    return result[()] if result.ndim == 0 else result


def Sii2T_Double(
    S: Union[float, int, np.ndarray],
    f: Union[float, np.ndarray],
    R: float = 50,
) -> Union[float, np.ndarray]:
    r"""Invert the matched-load two-sided current PSD to temperature.

    Uses the same convention as :func:`T2Sii_Double`. Densities at or below
    the positive-frequency vacuum floor ``hf/(2R)`` map to 0 K.
    """
    if not np.isfinite(R) or R <= 0:
        raise ValueError("R must be finite and positive.")
    density, frequency = np.broadcast_arrays(
        np.asarray(S, dtype=float), np.asarray(f, dtype=float)
    )
    if np.any(~np.isfinite(frequency)):
        raise ValueError("Frequency must be finite.")
    vacuum = np.abs(h * frequency) / (2 * R)
    thermal = np.maximum(
        density - np.where(frequency > 0, vacuum, 0.0),
        0.0,
    )
    with np.errstate(divide='ignore', invalid='ignore'):
        temperature = np.abs(h * frequency) / kb / np.log1p(vacuum / thermal)
    temperature = np.where(
        frequency == 0,
        thermal * (2 * R) / kb,
        temperature,
    )
    return temperature[()] if temperature.ndim == 0 else temperature

def T2Sii_Single(
    T: Union[float, int, np.ndarray],
    f: Union[float, np.ndarray],
    R: float = 50,
) -> Union[float, np.ndarray]:
    """Sum the matched-load positive and negative sidebands.

    The classical single-sided limit is ``kT/R``; at zero temperature the
    result is the single-sided vacuum noise ``hf/(2R)`` for ``f > 0``.
    """
    return T2Sii_Double(T, f, R) + T2Sii_Double(T, -np.asarray(f), R)


def Sii2T_Single(
    S: Union[float, int, np.ndarray],
    f: Union[float, np.ndarray],
    R: float = 50,
) -> Union[float, np.ndarray]:
    r"""Invert a single-sided matched-load current PSD to kelvin.

    The single-sided density is first decomposed into its negative-frequency
    sideband, which has no vacuum contribution, and then inverted with
    :func:`Sii2T_Double`. Values at the vacuum floor return 0 K.
    """
    negative_frequency = -np.abs(np.asarray(f, dtype=float))
    return Sii2T_Double(
        Sii_S2D(S, negative_frequency, R),
        negative_frequency,
        R,
    )

def Sii_D2S(S: Union[float, int, np.ndarray], f: Union[float, np.ndarray], R: float = 50) -> Union[float, np.ndarray]:
    r"""
    Convert Double-sided Current Noise Density to Single-sided.
    
    Optimization:
        Uses direct algebraic relationship instead of converting to Temperature first.
        This avoids 'inf'/'nan' errors caused by logarithms when input noise 
        is close to or below the vacuum limit due to data fluctuations.
        
    Math:
        S_{single} = 2 * S_{double} - \frac{hf}{2R}
        (Note: hf/2R is the matched-load vacuum term at positive f.)

    Args:
        S: Double-sided noise spectral density [A^2/Hz]
        f: Frequency [Hz]
        R: Resistance [Ohm]
    """
    S = np.asarray(S)
    f = np.asarray(f)

    vacuum_term = h * f / (2 * R)
    S_single = 2 * S - vacuum_term
    
    return S_single

def Sii_S2D(S: Union[float, int, np.ndarray], f: Union[float, np.ndarray], R: float = 50) -> Union[float, np.ndarray]:
    r"""
    Convert Single-sided Current Noise Density to Double-sided Current Noise Density.
    
    This function performs the inverse algebraic operation of Sii_D2S.
    
    Math:
        S_{double} = \frac{1}{2} S_{single} + \frac{hf}{4R}

    The vacuum term assumes the matched-load convention of T2Sii_Double; it is
    not the four-times-larger short-circuit current convention.
    
    Args:
        S (Union[float, int, np.ndarray]): Single-sided noise spectral density [A^2/Hz].
        f (Union[float, np.ndarray]): Frequency [Hz].
        R (float): Resistance [Ohm]. Default is 50.

    Returns:
        Union[float, np.ndarray]: Double-sided noise spectral density [A^2/Hz].
    """
    S = np.asarray(S)
    f = np.asarray(f)
    
    vacuum_term_quarter = h * f / (4 * R)
    
    return 0.5 * S + vacuum_term_quarter

def Sii_A2dBm(Sii: Union[float, np.ndarray], R: float = 50) -> Union[float, np.ndarray]:
    """
    Converts Current Spectral Density (A^2/Hz) to Power Spectral Density in dBm/Hz.

    Args:
        Sii (float or np.ndarray): Current spectral density [A^2/Hz].

    Returns:
        float or np.ndarray: Power spectral density [dBm/Hz].
    """
    # P = I^2 * R. Convert to mW (1e-3 factor) then to dB.
    return 10 * np.log10(Sii * R / 1e-3)

def Sii_dBm2A(Sii_dBm: Union[float, np.ndarray], R: float = 50) -> Union[float, np.ndarray]:
    """
    Converts Power Spectral Density (dBm/Hz) back to Current Spectral Density (A^2/Hz).

    Args:
        Sii_dBm (float or np.ndarray): Power spectral density [dBm/Hz].

    Returns:
        float or np.ndarray: Current spectral density [A^2/Hz].
    """
    # Inverse of 10*log10(P/1mW)
    return 10**(Sii_dBm / 10) * 1e-3 / R

def Sii_dBm2temp(Sii_dBm: Union[float, np.ndarray], f: float = 6.7e9, R: float = 50) -> Union[float, np.ndarray]:
    """
    Converts Noise Power (dBm/Hz) directly to Noise Temperature (K).
    Wrapper combining Sii_dBm2A and Sii2T_Double.

    Args:
        Sii_dBm (float or np.ndarray): Power spectral density [dBm/Hz].
        f (float): Frequency [Hz]. Defaults to 6.7e9 for backward compatibility.
        R (float): Load resistance [Ohm]. Default is 50.
    """
    return Sii2T_Double(Sii_dBm2A(Sii_dBm, R=R), f=f, R=R)

def Svv_V2dBm(Svv: Union[float, np.ndarray], R: float = 50) -> Union[float, np.ndarray]:
    r"""
    Converts Voltage Spectral Density (V^2/Hz) to Power Spectral Density in dBm/Hz.
    
    Math:
        P = \frac{V^2}{R} \implies P_{dBm} = 10 \log_{10}\left( \frac{S_{vv}/R}{1\text{mW}} \right)

    Args:
        Svv (float or np.ndarray): Voltage spectral density [V^2/Hz].

    Returns:
        Union[float, np.ndarray]: Power spectral density [dBm/Hz].
    """
    # Convert V^2/Hz to W/Hz (divide by R), then normalize to 1mW (1e-3)
    return 10 * np.log10((Svv / R) / 1e-3)

def Svv_dBm2V(Svv_dBm: Union[float, np.ndarray], R: float = 50) -> Union[float, np.ndarray]:
    r"""
    Converts Power Spectral Density (dBm/Hz) back to Voltage Spectral Density (V^2/Hz).

    Math:
        S_{vv} = P_{Linear} \times R

    Args:
        Svv_dBm (float or np.ndarray): Power spectral density [dBm/Hz].

    Returns:
        Union[float, np.ndarray]: Voltage spectral density [V^2/Hz].
    """
    # Convert dBm to mW (10^(x/10)), convert mW to W (1e-3), then convert W to V^2 (multiply by R)
    return 10**(Svv_dBm / 10) * 1e-3 * R

def S_V2I(Svv: Union[float, np.ndarray], R: float = 50) -> Union[float, np.ndarray]:
    r"""
    Converts Voltage Spectral Density (V^2/Hz) to Current Spectral Density (A^2/Hz).

    Math:
        S_{ii} = \frac{S_{vv}}{R}

    Args:
        Svv (float or np.ndarray): Voltage spectral density [V^2/Hz].

    Returns:
        Union[float, np.ndarray]: Current spectral density [A^2/Hz].
    """
    return Svv / R**2

def S_I2V(Sii: Union[float, np.ndarray], R: float = 50) -> Union[float, np.ndarray]:
    r"""
    Converts Current Spectral Density (A^2/Hz) to Voltage Spectral Density (V^2/Hz).

    Math:
        S_{vv} = S_{ii} \times R

    Args:
        Sii (float or np.ndarray): Current spectral density [A^2/Hz].

    Returns:
        Union[float, np.ndarray]: Voltage spectral density [V^2/Hz].
    """
    return Sii * R**2

def cal_Teff_byS(Splus: float, Sminus: float, ff: float = 6.7e9) -> float:
    r"""
    Calculates effective temperature using the Sideband Asymmetry method.
    Using the ratio of noise at positive and negative frequencies.

    Math:
        \frac{S(\omega)}{S(-\omega)} = e^{\frac{\hbar \omega}{k_B T}}

    Args:
        Splus (float): Noise density at +f.
        Sminus (float): Noise density at -f.
        ff (float): Frequency [Hz].

    Returns:
        float: Effective Temperature [K].
    """
    return hbar * 2 * np.pi * ff / kb / np.log(Splus / Sminus)

def cal_Teff_byST(T: float, ff: float = 6.7e9) -> float:
    """
    Verification helper: Calculates T_eff from a given T to check consistency.
    """
    Splus = T2Sii_Double(T, ff)
    Sminus = T2Sii_Double(T, -ff)
    return cal_Teff_byS(Splus, Sminus, ff)

def S_transmission(S_in: Union[float, np.ndarray], 
                   ff: float = 6.7e9, 
                   T_setup: np.ndarray = np.array([290, 45, 3.5, 0.9, 0.1, 0.01]), 
                   attenuationindB: np.ndarray = np.array([40, 1, 10, 10, 20, 10])) -> Union[float, np.ndarray]:
    """
    Calculates the output noise spectral density (double-sided) after passing through a cascade of attenuators
    at different temperature stages (Friis formula for passive components).

    Model:
        S_{out} = S_{in} * A + S_{thermal} * (1 - A)
        Where A is the power transmission factor (0 < A <= 1). This rule is
        applied to every stage, including the first stage in the chain.

    Convention:
        ``S_in``, ``S_thermal`` and ``S_out`` are matched-load, two-sided
        current PSDs at the requested signed frequency, exactly as returned by
        :func:`T2Sii_Double`. The stage reservoir therefore contributes its
        positive-frequency vacuum term at ``T = 0`` as well as its thermal
        occupation. At ``T = 0`` and no input noise, ``S_out`` remains
        ``hf/(2R)`` instead of decaying with attenuation. Do not substitute the
        short-circuit current PSD (four times larger) for only the chain or
        only the input: the dBm/Hz calibration uses the same matched-load
        convention, and a shorted XY port is handled by its own circuit rate.

    Args:
        S_in (float or np.ndarray): Input noise spectral density [A^2/Hz].
        ff (float): Frequency [Hz].
        T_setup (np.ndarray): Array of temperatures for each stage [K].
        attenuationindB (np.ndarray): Array of power attenuation values in dB
            for each stage. They are converted with ``A = 10**(-dB / 10)``.

    Returns:
        Union[float, np.ndarray]: Output noise spectral density [A^2/Hz].
    """
    attenuation = 10**(-attenuationindB / 10)

    S_transmission = (
        S_in * attenuation[0]
        + (1 - attenuation[0]) * T2Sii_Double(T_setup[0], ff)
    )

    for ii in range(1, len(T_setup)):
        S_transmission = attenuation[ii] * S_transmission + (1 - attenuation[ii]) * T2Sii_Double(T_setup[ii], ff)
        
    return S_transmission


def find_psd_peaks(
    frequency: Union[Sequence[float], np.ndarray],
    psd,
    *,
    labels: Optional[Sequence[str]] = None,
    is_plot: bool = False,
    ax=None,
    title: Optional[str] = "PSD peak detection",
    frequency_unit: str = "Hz",
    psd_unit: str = "V^2/Hz",
    prominence: float = 3.0,
    distance: int = 8,
    width: int = 1,
    smooth_window: int = 9,
    baseline_window: int = 0,
    show_peak_frequencies: bool = False,
    peak_frequency_unit: Optional[str] = None,
    peak_frequency_decimals: int = 2,
    show_common_peak_lines: bool = False,
    common_peak_tolerance: float = 0.02,
):
    """Find prominent peaks in one or more noise PSD traces.

    ``frequency`` is a shared frequency array. ``psd`` may be a one-dimensional
    array, a two-dimensional array with shape ``(n_traces, n_frequency)``, or a
    mapping from trace labels to one-dimensional arrays. Detection is performed
    on an equally-spaced ``log10(frequency)`` grid, which also handles
    logarithmically spaced or mildly irregular input data.

    Args:
        frequency: Frequency samples. Values must be finite, positive, and
            strictly increasing after sorting.
        psd: Linear PSD values. A mapping or 2-D array enables multi-trace
            detection. All traces use the same frequency array.
        labels: Optional labels for rows of a 2-D PSD array.
        is_plot: If true, plot each PSD and mark the detected peaks.
        ax: Optional Matplotlib axes. A new axes is created when omitted.
        title: Plot title; set to ``None`` to omit it.
        frequency_unit, psd_unit: Axis-label units shown when plotting.
        prominence: Minimum peak prominence in dB after baseline removal.
        distance, width: Minimum peak distance and width in samples on the
            internal uniform log-frequency grid.
        smooth_window: Savitzky-Golay window length; set to 0 or 1 to disable.
        baseline_window: Median-filter window for a slowly varying baseline;
            set to 0 to detect against the smoothed PSD directly.
        show_peak_frequencies: Annotate every detected peak on the plot when
            ``is_plot`` is true.
        peak_frequency_unit: Annotation unit, one of ``Hz``, ``kHz``, ``MHz``,
            or ``GHz``. ``None`` selects a readable unit for each peak.
        peak_frequency_decimals: Number of decimal places in peak annotations.
        show_common_peak_lines: For multiple traces, replace markers for peaks
            shared by at least two traces with one vertical dashed line and a
            frequency annotation.
        common_peak_tolerance: Matching tolerance for common peaks in decades
            of frequency (``0.02`` is approximately 4.7 percent).

    Returns:
        A one-dimensional NumPy array for one trace, or a dictionary mapping
        trace labels to peak-frequency arrays for multiple traces.
    """
    from scipy.interpolate import PchipInterpolator
    from scipy.ndimage import median_filter
    from scipy.signal import find_peaks, savgol_filter

    if peak_frequency_unit is not None:
        peak_frequency_unit = str(peak_frequency_unit)
        if peak_frequency_unit not in {"Hz", "kHz", "MHz", "GHz"}:
            raise ValueError("peak_frequency_unit must be one of Hz, kHz, MHz, or GHz.")
    if int(peak_frequency_decimals) < 0:
        raise ValueError("peak_frequency_decimals must be non-negative.")
    if not np.isfinite(common_peak_tolerance) or common_peak_tolerance < 0:
        raise ValueError("common_peak_tolerance must be a finite, non-negative value.")

    freq = np.asarray(frequency, dtype=float).ravel()
    if freq.size < 3:
        raise ValueError("frequency must contain at least three samples.")
    if not np.all(np.isfinite(freq)) or np.any(freq <= 0):
        raise ValueError("frequency must contain only finite, positive values.")
    order = np.argsort(freq)
    freq = freq[order]
    if np.any(np.diff(freq) <= 0):
        raise ValueError("frequency values must be unique.")

    if isinstance(psd, Mapping):
        trace_items = [(str(name), values) for name, values in psd.items()]
        if not trace_items:
            raise ValueError("psd mapping must contain at least one trace.")
        multi_trace = True
    else:
        psd_array = np.asarray(psd, dtype=float)
        if psd_array.ndim == 1:
            trace_items = [("psd", psd_array)]
            multi_trace = False
        elif psd_array.ndim == 2:
            if psd_array.shape[1] != freq.size:
                raise ValueError(
                    "A 2-D psd array must have shape (n_traces, n_frequency)."
                )
            if psd_array.shape[0] == 0:
                raise ValueError("A 2-D psd array must contain at least one trace.")
            if labels is None:
                trace_labels = [f"psd_{index}" for index in range(psd_array.shape[0])]
            else:
                trace_labels = [str(label) for label in labels]
                if len(trace_labels) != psd_array.shape[0]:
                    raise ValueError("labels must have one entry per PSD trace.")
            trace_items = list(zip(trace_labels, psd_array))
            multi_trace = True
        else:
            raise ValueError("psd must be 1-D, 2-D, or a mapping of 1-D arrays.")

    def detect(values):
        values = np.asarray(values, dtype=float).ravel()
        if values.size != freq.size:
            raise ValueError("Each PSD trace must have the same length as frequency.")
        values = values[order]
        valid = np.isfinite(values) & (values > 0)
        if np.count_nonzero(valid) < 3:
            raise ValueError("Each PSD trace needs at least three positive finite samples.")
        x = np.log10(freq[valid])
        z = 10.0 * np.log10(values[valid])
        x_uniform = np.linspace(x[0], x[-1], max(256, x.size * 8))
        z_uniform = PchipInterpolator(x, z)(x_uniform)

        window = int(smooth_window)
        if window > 1:
            window = min(window, z_uniform.size if z_uniform.size % 2 else z_uniform.size - 1)
            if window >= 3:
                if window % 2 == 0:
                    window -= 1
                z_work = savgol_filter(z_uniform, window, 2)
            else:
                z_work = z_uniform
        else:
            z_work = z_uniform

        baseline_size = int(baseline_window)
        if baseline_size > 1:
            baseline_size = min(baseline_size, z_work.size)
            if baseline_size % 2 == 0:
                baseline_size -= 1
            baseline = median_filter(z_work, size=max(3, baseline_size), mode="nearest")
            signal = z_work - baseline
        else:
            signal = z_work

        peak_indices, _ = find_peaks(
            signal,
            prominence=float(prominence),
            distance=max(1, int(distance)),
            width=max(1, int(width)),
        )
        return 10.0 ** x_uniform[peak_indices], valid, values

    peak_results = {}
    plot_items = []
    for name, values in trace_items:
        peaks, valid, sorted_values = detect(values)
        peak_results[name] = peaks
        plot_items.append((name, valid, sorted_values, peaks))

    common_peaks = np.array([], dtype=float)
    shared_peak_masks = [np.zeros(item[3].size, dtype=bool) for item in plot_items]
    if show_common_peak_lines and multi_trace and len(plot_items) > 1:
        candidates = sorted(
            (float(np.log10(peak)), trace_index, peak_index)
            for trace_index, item in enumerate(plot_items)
            for peak_index, peak in enumerate(item[3])
        )
        clusters = []
        for log_peak, trace_index, peak_index in candidates:
            matching = [
                cluster for cluster in clusters
                if abs(log_peak - cluster["center"]) <= common_peak_tolerance
                and trace_index not in cluster["traces"]
            ]
            if matching:
                cluster = min(matching, key=lambda item: abs(log_peak - item["center"]))
                cluster["entries"].append((log_peak, trace_index, peak_index))
                cluster["traces"].add(trace_index)
                cluster["center"] = float(np.mean([entry[0] for entry in cluster["entries"]]))
            else:
                clusters.append({
                    "center": log_peak,
                    "traces": {trace_index},
                    "entries": [(log_peak, trace_index, peak_index)],
                })
        shared_clusters = [cluster for cluster in clusters if len(cluster["traces"]) >= 2]
        common_peaks = np.asarray([10.0 ** cluster["center"] for cluster in shared_clusters])
        for cluster in shared_clusters:
            for _, trace_index, peak_index in cluster["entries"]:
                shared_peak_masks[trace_index][peak_index] = True

    if is_plot:
        import matplotlib.pyplot as plt

        created_axes = ax is None
        if ax is None:
            _, ax = plt.subplots(figsize=(9, 5))
        for trace_index, (name, valid, sorted_values, peaks) in enumerate(plot_items):
            ax.loglog(freq[valid], sorted_values[valid], label=name, linewidth=1.4)
            if peaks.size:
                peak_values = np.interp(
                    np.log10(peaks), np.log10(freq[valid]), np.log10(sorted_values[valid])
                )
                marker_mask = ~shared_peak_masks[trace_index]
                if np.any(marker_mask):
                    ax.scatter(
                        peaks[marker_mask], 10.0 ** peak_values[marker_mask],
                        marker="o", zorder=3,
                    )
        ax.set_xlabel(f"Frequency ({frequency_unit})")
        ax.set_ylabel(f"{psd_unit}")
        if title:
            ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
        if ax.lines:
            ax.legend()

        if show_peak_frequencies or common_peaks.size:
            offsets = (12, -18, 30, -36, 48, -54, 66, -72)
            unit_scales = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9}

            def format_peak_frequency(value):
                unit = peak_frequency_unit
                if unit is None:
                    magnitude = abs(float(value))
                    unit = (
                        "GHz" if magnitude >= 1e9 else
                        "MHz" if magnitude >= 1e6 else
                        "kHz" if magnitude >= 1e3 else "Hz"
                    )
                scaled = float(value) / unit_scales[unit]
                return f"{scaled:.{int(peak_frequency_decimals)}f} {unit}"

            if common_peaks.size:
                for index, common_peak in enumerate(common_peaks):
                    ax.axvline(
                        common_peak, color="0.25", linestyle="--",
                        linewidth=1.0, alpha=0.7, zorder=1,
                    )
                    ax.annotate(
                        format_peak_frequency(common_peak),
                        xy=(common_peak, 0.98),
                        xycoords=("data", "axes fraction"),
                        xytext=(0, -6 - 18 * (index % 3)),
                        textcoords="offset points",
                        ha="center",
                        va="top",
                        fontsize=8,
                        rotation=90,
                        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.8},
                    )

            ax.figure.canvas.draw()
            lane_last_x = []
            for trace_index, (_, valid, sorted_values, peaks) in enumerate(plot_items):
                annotation_mask = ~shared_peak_masks[trace_index]
                if not peaks.size or not show_peak_frequencies or not np.any(annotation_mask):
                    continue
                annotated_peaks = peaks[annotation_mask]
                x_pixels = ax.transData.transform(
                    np.column_stack((annotated_peaks, np.ones(annotated_peaks.size)))
                )[:, 0]
                for peak, x_pixel in zip(annotated_peaks, x_pixels):
                    lane = next(
                        (index for index, previous_x in enumerate(lane_last_x)
                         if x_pixel - previous_x >= 55.0),
                        len(lane_last_x),
                    )
                    if lane == len(lane_last_x):
                        lane_last_x.append(x_pixel)
                    else:
                        lane_last_x[lane] = x_pixel
                    offset = offsets[(lane + 2 * trace_index) % len(offsets)]
                    peak_value = np.interp(
                        np.log10(peak), np.log10(freq[valid]), np.log10(sorted_values[valid])
                    )
                    ax.annotate(
                        format_peak_frequency(peak),
                        xy=(peak, 10.0 ** peak_value),
                        xytext=(0, offset),
                        textcoords="offset points",
                        ha="center",
                        va="bottom" if offset > 0 else "top",
                        fontsize=8,
                        rotation=35,
                        arrowprops={"arrowstyle": "-", "lw": 0.6, "alpha": 0.55},
                        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.75},
                    )
        ax.figure.tight_layout()
        if created_axes:
            plt.show()

    return peak_results if multi_trace else peak_results["psd"]


class _PSDMode(_NamedTuple):
    source: str
    fields: tuple[str, ...]
    bandwidth_factor: Optional[int]  # None for raw power
    label: str


# Preserve the original iteration order for callers comparing historical modes.
PSD_MODE_SPECS = {
    "rpwr_over_bandwidth": _PSDMode(
        "rpwr", ("rpwr",), 1, "Historical total: rpwr / bandwidth"
    ),
    "rpwr_raw": _PSDMode(
        "rpwr_raw", ("rpwr",), None, "Diagnostic: raw rpwr (V^2)"
    ),
    "xy_stddev2_over_bandwidth": _PSDMode(
        "xy_stddev", ("xstddev", "ystddev"), 1,
        "Historical centered: (xstddev^2 + ystddev^2) / bandwidth",
    ),
    "rstddev2_over_bandwidth": _PSDMode(
        "rstddev", ("rstddev",), 1, "Diagnostic: rstddev^2 / bandwidth"
    ),
    "xy_psd_onesided": _PSDMode(
        "xy_stddev", ("xstddev", "ystddev"), 2,
        "One-sided centered: (xstddev^2 + ystddev^2) / (2 * bandwidth)",
    ),
    "rpwr_psd_onesided": _PSDMode(
        "rpwr", ("rpwr",), 2, "One-sided total: rpwr / (2 * bandwidth)"
    ),
}
PSD_MODES = tuple(PSD_MODE_SPECS)
PSD_MODE_LABELS = {key: spec.label for key, spec in PSD_MODE_SPECS.items()}
PSD_ONESIDED_PAIR = ("xy_psd_onesided", "rpwr_psd_onesided")
PSD_HISTORICAL_PAIR = ("xy_stddev2_over_bandwidth", "rpwr_over_bandwidth")
# Legacy group keys retain their historical normalization.
PSD_LEGACY_KEYS = {
    "psd_xy": "xy_stddev2_over_bandwidth",
    "psd_rpwr": "rpwr_over_bandwidth",
    "psd_rpwr_raw": "rpwr_raw",
    "psd_rstddev": "rstddev2_over_bandwidth",
}


def process_psd(
    frequency: Union[float, np.ndarray],
    bandwidth: Union[float, np.ndarray],
    mode: str = "xy_psd_onesided",
    *,
    rpwr: Optional[Union[float, np.ndarray]] = None,
    xstddev: Optional[Union[float, np.ndarray]] = None,
    ystddev: Optional[Union[float, np.ndarray]] = None,
    rstddev: Optional[Union[float, np.ndarray]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert RMS-normalized lock-in sweep statistics to voltage spectra.

    For locally white noise with one-sided PSD S, each quadrature has
    variance S * B. B is the one-sided low-pass noise equivalent power
    bandwidth (NEPBW) in Hz, which can differ from the -3 dB bandwidth.
    These conversions apply to raw quadrature statistics. Do not apply
    them to spectra already normalized per Hz.

    In MFLI sweeps, ``bandwidth`` is the one-sided LPF NEPBW. LabOne
    Sweeper's ``Power R 1Hz Bandwidth`` matches ``rpwr_over_bandwidth``
    (``rpwr / B = 2 * rpwr_psd_onesided``). Its expectation for zero-mean,
    locally white noise is 2 * S.

    Args:
        frequency: Sweep frequencies in Hz.
        bandwidth: One-sided low-pass NEPBW B in Hz at each frequency.
        mode: The default ``xy_psd_onesided`` returns centered noise
            (xstddev**2 + ystddev**2) / (2 * B). ``rpwr_psd_onesided``
            returns rpwr / (2 * B), including coherent mean power.
            Historical ``xy_stddev2_over_bandwidth`` and ``rpwr_over_bandwidth``
            divide the same numerators by B. ``rstddev2_over_bandwidth``
            returns the signal-dependent radius variance divided by B.
            ``rpwr_raw`` returns unnormalized power.
        rpwr, xstddev, ystddev, rstddev: Mean squared magnitude in V^2
            and standard deviations in V. Only the selected fields are needed.

    Returns:
        Detached one-dimensional (frequency, values) arrays. Values are
        in V^2/Hz except for ``rpwr_raw`` (V^2). Nonpositive or nonfinite B
        gives NaN in the one-sided modes. Historical modes retain NumPy
        division behavior.

    Raises:
        ValueError: For unknown modes, missing fields or inconsistent lengths.
    """
    if mode not in PSD_MODE_SPECS:
        raise ValueError(f"Unknown PSD mode {mode!r}. Use one of: {', '.join(PSD_MODES)}")

    freq = np.asarray(frequency, dtype=float).ravel()
    bw = np.asarray(bandwidth, dtype=float).ravel()
    if freq.size != bw.size:
        raise ValueError(
            f"frequency and bandwidth must have the same length; got {freq.size} and {bw.size}."
        )

    spec = PSD_MODE_SPECS[mode]
    fields = dict(rpwr=rpwr, xstddev=xstddev, ystddev=ystddev, rstddev=rstddev)
    inputs = []
    for name in spec.fields:
        if fields[name] is None:
            raise ValueError(f"PSD mode {mode!r} requires {' and '.join(spec.fields)}.")
        values = np.asarray(fields[name], dtype=float).ravel()
        if values.size != freq.size:
            raise ValueError(
                f"PSD mode {mode!r} requires {name} to have length {freq.size}; got {values.size}."
            )
        inputs.append(values)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if spec.source == "xy_stddev":
            power = inputs[0]**2 + inputs[1]**2
        elif spec.source == "rstddev":
            power = inputs[0]**2
        else:
            power = inputs[0]

        if spec.bandwidth_factor is None:
            result = power.copy()
        elif spec.bandwidth_factor == 2:
            result = np.divide(
                power, 2 * bw, out=np.full_like(power, np.nan),
                where=np.isfinite(bw) & (bw > 0),
            )
        else:
            result = power / bw

    return freq.copy(), result


def compare_psd(
    frequency: Union[float, np.ndarray],
    psd_a: Union[float, np.ndarray],
    psd_b: Union[float, np.ndarray],
) -> dict[str, dict[str, Union[float, int]]]:
    """Compare two PSD arrays using pointwise relative error statistics.

    Returns a mapping with ``all`` and ``nonzero_frequency`` entries, each
    holding the point count plus median, 95th-percentile, and maximum
    relative error against the larger magnitude of the two traces.
    """
    freq = np.asarray(frequency, dtype=float).ravel()
    first = np.asarray(psd_a, dtype=float).ravel()
    second = np.asarray(psd_b, dtype=float).ravel()
    if not (freq.size == first.size == second.size):
        raise ValueError(
            "frequency and both PSD arrays must have the same length; "
            f"got {freq.size}, {first.size}, and {second.size}."
        )

    both_finite = np.isfinite(freq) & np.isfinite(first) & np.isfinite(second)
    denominator = np.maximum(
        np.maximum(np.abs(first), np.abs(second)),
        np.finfo(float).tiny,
    )
    # Invalid bandwidth can leave infinities in legacy traces. Only compute
    # differences for finite pairs, avoiding spurious inf - inf warnings.
    relative_error = np.zeros_like(first)
    relative_error[both_finite] = (
        np.abs(first[both_finite] - second[both_finite]) / denominator[both_finite]
    )
    comparison: dict[str, dict[str, Union[float, int]]] = {}
    for name, mask in (
        ("all", both_finite),
        ("nonzero_frequency", both_finite & (freq != 0)),
    ):
        values = relative_error[mask]
        if values.size:
            comparison[name] = {
                "points": int(values.size),
                "median_relative_error": float(np.median(values)),
                "p95_relative_error": float(np.percentile(values, 95)),
                "max_relative_error": float(np.max(values)),
            }
    return comparison


def _psd_axis_modes(ax, modes, *, allow_mixed=False):
    """Only surviving PSD lines constrain the normalization of new traces."""
    previous = set()
    for line in getattr(ax, "lines", ()):
        mode = getattr(line, "_pysuqu_psd_mode", None)
        if mode in PSD_MODE_SPECS:
            previous.add(mode)
    combined = previous.union(mode for mode in modes if mode in PSD_MODE_SPECS)
    factors = {PSD_MODE_SPECS[mode].bandwidth_factor for mode in combined}
    if len(factors) > 1 and (previous or not allow_mixed):
        raise ValueError("Cannot mix PSD normalizations. Select a common psd_key or use separate axes.")
    return combined


def _psd_axis_label(modes):
    """Describe the normalization of the traces actually selected."""
    factors = {PSD_MODE_SPECS[m].bandwidth_factor for m in modes if m in PSD_MODE_SPECS}
    if factors == {None}:
        return "Raw power (V$^2$)"
    if None in factors:
        return "PSD (V$^2$/Hz) and raw power (V$^2$)"
    if factors == {2}:
        return "One-sided PSD (V$^2$/Hz)"
    if factors == {1}:
        if set(modes) == {"rstddev2_over_bandwidth"}:
            return "Radius variance / B (V$^2$/Hz)"
        return "Historical PSD (/B, V$^2$/Hz)"
    return "PSD (V$^2$/Hz)"


def plot_psd(
    frequency: Union[float, np.ndarray],
    psd_by_mode: Mapping[str, Union[np.ndarray, None]],
    *,
    ax=None,
    title: Optional[str] = None,
    ylabel: Optional[str] = None,
    include_raw: bool = False,
    include_legacy: bool = False,
):
    """Plot available spectra and return ``(figure, ax)``.

    When one-sided traces are present, hide historical /B and radius traces
    unless ``include_legacy=True``. A historical-only mapping works unchanged.
    Raw power (V^2) requires ``include_raw=True``. The default axis label
    reflects the selected units. Reusing axes requires the same normalization.
    """
    import matplotlib.pyplot as plt

    freq = np.asarray(frequency, dtype=float).ravel()
    if ax is None:
        _, ax = plt.subplots()
    figure = ax.figure

    one_sided = any(psd_by_mode.get(key) is not None for key in PSD_ONESIDED_PAIR)
    traces = {}
    for mode, values in psd_by_mode.items():
        spec = PSD_MODE_SPECS.get(mode)
        if one_sided and not include_legacy and spec and spec.bandwidth_factor == 1:
            continue
        if mode == "rpwr_raw" and not include_raw:
            continue
        if values is None:
            continue
        psd = np.asarray(values, dtype=float).ravel()
        if psd.size != freq.size:
            raise ValueError(
                f"PSD mode {mode!r} has length {psd.size}; expected {freq.size}."
            )
        mask = np.isfinite(freq) & np.isfinite(psd) & (freq > 0) & (psd > 0)
        if not np.any(mask):
            continue
        order = np.argsort(freq[mask])
        traces[mode] = freq[mask][order], psd[mask][order]

    # Explicit comparisons may mix conventions in a single call on fresh axes.
    plotted_modes = _psd_axis_modes(ax, traces, allow_mixed=include_raw or include_legacy)
    for mode, (x, y) in traces.items():
        line, = ax.loglog(x, y, label=PSD_MODE_LABELS.get(mode, mode), linewidth=1.5)
        line._pysuqu_psd_mode = mode

    if title:
        ax.set_title(title)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(_psd_axis_label(plotted_modes) if ylabel is None else ylabel)
    ax.grid(True, which="both", alpha=0.3)
    if ax.lines:
        ax.legend()
    return figure, ax


def _group_psd_mode(item):
    """Infer a convention for saved groups that predate mode metadata."""
    if item.get("psd_mode"):
        return item["psd_mode"]
    available = item.get("psd_by_mode") or {}
    for mode in (*PSD_ONESIDED_PAIR, *PSD_HISTORICAL_PAIR, "rstddev2_over_bandwidth", "rpwr_raw"):
        if available.get(mode) is not None:
            return mode
    return next((mode for key, mode in PSD_LEGACY_KEYS.items() if item.get(key) is not None), None)


def plot_psd_groups(
    data,
    group_ids=None,
    psd_key: str = "psd",
    *,
    ax=None,
    title: Optional[str] = "Group PSD",
    ylabel: Optional[str] = None,
    group_labels: Optional[Sequence[str]] = None,
    colors: Optional[Sequence] = None,
    cmap="tab20",
    legend: bool = True,
    legend_loc: Optional[str] = None,
    legend_ncol: Optional[int] = None,
    legend_outside_threshold: int = 10,
    legend_kwargs: Optional[Mapping] = None,
):
    """Plot selected processed H5 groups on one PSD axes.

    Args:
        data: Mapping returned by a group-processing workflow. Each item must
            provide ``freq``, the selected PSD under ``psd_key`` (or in
            ``psd_by_mode``), and may provide ``group_id``/``label`` metadata.
        group_ids: Optional group ids or sample paths to include. ``None`` plots
            every group in insertion order.
        psd_key: Item key or canonical mode in ``psd_by_mode``. Use an
            explicit common mode if groups have different normalizations.
        ax: Existing Matplotlib axes with compatible PSD normalization.
            Clear the axes before switching conventions.
        title: Plot title. Set to ``None`` to omit it.
        ylabel: Override the automatic normalization and units label.
        group_labels: Optional labels in selected-group order.
        colors: Optional explicit color sequence, one color per plotted group.
        cmap: Colormap name or Matplotlib colormap used when ``colors`` is not
            provided. The default uses ``tab20`` up to 20 groups and switches
            to ``viridis`` for larger collections to avoid color repetition.
        legend: Whether to add a legend.
        legend_loc: Explicit Matplotlib legend location. When omitted, small
            collections use ``"best"`` and large collections move outside the
            axes.
        legend_ncol: Explicit number of legend columns.
        legend_outside_threshold: Move the automatic legend outside the axes
            when the number of plotted groups exceeds this value.
        legend_kwargs: Additional keyword arguments passed to ``ax.legend``.

    Returns:
        ``(figure, ax)`` with one line per selected group. The legend uses each
        group's H5 ``label`` and falls back to ``group_id``.
    """
    import matplotlib.pyplot as plt

    if not data:
        raise ValueError("No processed H5 groups are available for plotting.")

    if group_ids is None:
        selected = list(data.items())
    else:
        if isinstance(group_ids, (str, int)):
            group_ids = [group_ids]
        wanted = {str(group_id) for group_id in group_ids}
        selected = [
            (sample_path, item)
            for sample_path, item in data.items()
            if str(item.get("group_id")) in wanted
            or str(sample_path) in wanted
        ]
        if not selected:
            raise ValueError(f"No requested groups found: {sorted(wanted)}")

    if legend_outside_threshold < 0:
        raise ValueError("legend_outside_threshold must be non-negative.")

    plot_items = []
    for sid, (sample_path, item) in enumerate(selected):
        if psd_key in item:
            psd = item[psd_key]
        else:
            psd = (item.get("psd_by_mode") or {}).get(psd_key)
        if psd is None:
            group_name = item.get("group_id", sample_path)
            raise ValueError(f"PSD key {psd_key!r} is unavailable for group {group_name}.")

        frequency = np.asarray(item["freq"], dtype=float).ravel()
        values = np.asarray(psd, dtype=float).ravel()
        if frequency.shape != values.shape:
            group_name = item.get("group_id", sample_path)
            raise ValueError(f"Frequency and PSD lengths differ for group {group_name}.")

        mask = np.isfinite(frequency) & np.isfinite(values) & (frequency > 0) & (values > 0)
        if not np.any(mask):
            continue
        order = np.argsort(frequency[mask])
        if group_labels is not None and sid < len(group_labels):
            group_label = group_labels[sid]
        else:
            group_label = item.get("label") or f"group={item.get('group_id', sample_path)}"
        if psd_key == "psd":
            mode = _group_psd_mode(item)
        else:
            mode = PSD_LEGACY_KEYS.get(psd_key, psd_key)
        plot_items.append((frequency[mask][order], values[mask][order], group_label, mode))

    plotted_modes = _psd_axis_modes(ax, (mode for _, _, _, mode in plot_items))
    n_groups = len(plot_items)
    if colors is not None:
        line_colors = list(colors)
        if len(line_colors) < n_groups:
            raise ValueError(
                f"colors must provide at least one color per plotted group; "
                f"got {len(line_colors)} for {n_groups} groups."
            )
    else:
        if cmap == "tab20" and n_groups > 20:
            cmap = "viridis"
        color_map = plt.get_cmap(cmap)
        sample_points = np.linspace(0.0, 1.0, max(n_groups, 1))
        line_colors = [color_map(point) for point in sample_points]

    legend_options = dict(legend_kwargs or {})
    has_explicit_legend_layout = any(
        key in legend_options for key in ("loc", "bbox_to_anchor")
    ) or legend_loc is not None
    auto_external_legend = (
        legend
        and n_groups > legend_outside_threshold
        and not has_explicit_legend_layout
    )

    if ax is None:
        figsize = (12, 5) if auto_external_legend else (9, 5)
        figure, ax = plt.subplots(figsize=figsize)
    else:
        figure = ax.figure

    for (frequency, values, group_label, mode), line_color in zip(plot_items, line_colors):
        line, = ax.loglog(frequency, values, label=group_label, color=line_color)
        line._pysuqu_psd_mode = mode

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(_psd_axis_label(plotted_modes) if ylabel is None else ylabel)
    if title:
        ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    if legend and ax.lines:
        if legend_loc is not None:
            legend_options.setdefault("loc", legend_loc)
        if legend_ncol is not None:
            legend_options.setdefault("ncol", legend_ncol)
        if auto_external_legend:
            legend_options.setdefault("loc", "upper left")
            legend_options.setdefault("bbox_to_anchor", (1.02, 1.0))
            legend_options.setdefault("borderaxespad", 0.0)
            legend_options.setdefault("fontsize", "small")
            if legend_ncol is None:
                legend_options.setdefault(
                    "ncol",
                    max(1, min(3, int(np.ceil(len(ax.lines) / 16.0)))),
                )
        else:
            legend_options.setdefault("loc", "best")
        ax.legend(**legend_options)

    if auto_external_legend:
        figure.tight_layout(rect=(0.0, 0.0, 0.72, 1.0))
    else:
        figure.tight_layout()
    return figure, ax


def compare_psd_groups(
    data,
    modes=None,
):
    """Compare like-normalized XY and total power in each group's panel.

    Defaults follow ``psd_mode``, preferring one-sided data when metadata is
    absent. Historical-only dictionaries remain supported. Pass mode names
    explicitly to override the pair or request a diagnostic.
    """
    import matplotlib.pyplot as plt

    if not data:
        raise ValueError("No processed H5 groups are available for plotting.")
    if isinstance(modes, str):
        modes = (modes,)

    figure, axes = plt.subplots(
        nrows=len(data),
        ncols=1,
        squeeze=False,
        figsize=(9, max(4.0, 3.8 * len(data))),
    )
    for axis, (sample_path, item) in zip(axes[:, 0], data.items()):
        available = dict(item.get("psd_by_mode") or {})
        for key, legacy_mode in PSD_LEGACY_KEYS.items():
            if item.get(key) is not None:
                available.setdefault(legacy_mode, item[key])
        mode = _group_psd_mode(item)
        if item.get("psd_mode") and item.get("psd") is not None:
            available.setdefault(mode, item["psd"])
        pair = PSD_ONESIDED_PAIR if mode in PSD_ONESIDED_PAIR else PSD_HISTORICAL_PAIR
        chosen = pair if modes is None else modes
        if modes is None and mode and not any(available.get(m) is not None for m in pair):
            chosen = (mode,)
        selected = {key: available.get(key) for key in chosen}
        check = item.get("crosscheck", {}).get("nonzero_frequency", {})
        title = f"group={item.get('group_id', sample_path)}"
        if item.get("label"):
            title += f" | label={item['label']}"
        if check and set(selected) == set(pair) and all(v is not None for v in selected.values()):
            title += f" | p95 relative error={check['p95_relative_error']:.2%}"
        plot_psd(
            item["freq"],
            selected,
            ax=axis,
            title=title,
            include_legacy=modes is not None,
            include_raw="rpwr_raw" in selected,
        )
    figure.tight_layout()
    return figure, axes


def convert_noise_psd_to_load(
    psd: PSDInput,
    R_m: float = 50.0,
    R_s: float = 50.0,
    R_l: float = 50.0,
    mode: PSDUnitMode = "dBm/Hz",
) -> PSDOutput:
    """Convert a measured noise spectrum to the spectrum at the actual load.

    The source is modeled as a Thevenin voltage-noise source with a series
    resistance R_s. The measurement instrument presents a resistance R_m,
    while the actual load presents a resistance R_l.

    Args:
        psd: Measured spectrum as a scalar or array-like value. Its unit is
            selected by ``mode``.
        R_m: Measurement instrument input resistance in ohms.
        R_s: Source output resistance in ohms.
        R_l: Actual load resistance in ohms.
        mode: Unit and quantity represented by ``psd``. Supported values are
            ``dBm/Hz`` and ``W/Hz`` for absorbed power; ``V^2/Hz`` and
            ``V/sqrt(Hz)`` for load voltage; and ``A^2/Hz`` and ``A/sqrt(Hz)``
            for load current.

    Returns:
        The corresponding spectrum at R_l in the same unit as ``psd``. A
        scalar input produces a float; an array-like input produces a NumPy
        float64 array with the same shape.

    Raises:
        ValueError: If a resistance is non-positive or non-finite, ``mode`` is
            unsupported, or a linear PSD or ASD input contains negative values.

    Notes:
        This corrects only for resistive loading. It does not remove the
        instrument noise floor or correct cable loss, amplifier noise, or
        frequency-dependent complex impedances.
    """
    resistances = np.asarray([R_m, R_s, R_l], dtype=np.float64)

    if not np.all(np.isfinite(resistances)) or np.any(resistances <= 0.0):
        raise ValueError("R_m, R_s, and R_l must be finite and positive.")

    supported_modes: Tuple[PSDUnitMode, ...] = (
        "dBm/Hz",
        "W/Hz",
        "V^2/Hz",
        "V/sqrt(Hz)",
        "A^2/Hz",
        "A/sqrt(Hz)",
    )
    if mode not in supported_modes:
        raise ValueError(
            f"Unsupported mode {mode!r}. Expected one of {supported_modes}."
        )

    measured = np.asarray(psd, dtype=np.float64)

    if mode != "dBm/Hz" and np.any(measured < 0.0):
        raise ValueError("Linear PSD and ASD values cannot be negative.")

    power_ratio: float = R_l * (R_s + R_m) ** 2 / (R_m * (R_s + R_l) ** 2)
    voltage_asd_ratio: float = R_l * (R_s + R_m) / (R_m * (R_s + R_l))
    current_asd_ratio: float = (R_s + R_m) / (R_s + R_l)

    if mode == "dBm/Hz":
        converted = measured + 10.0 * np.log10(power_ratio)
    elif mode == "W/Hz":
        converted = measured * power_ratio
    elif mode == "V^2/Hz":
        converted = measured * voltage_asd_ratio**2
    elif mode == "V/sqrt(Hz)":
        converted = measured * voltage_asd_ratio
    elif mode == "A^2/Hz":
        converted = measured * current_asd_ratio**2
    else:  # mode == "A/sqrt(Hz)"
        converted = measured * current_asd_ratio

    if converted.ndim == 0:
        return float(converted)

    return converted.astype(np.float64, copy=False)

def thermal_photon_noise(T_cav:float, kappa:float, chi:float, cavity_freq:float, PSD_freq:np.ndarray, S0:float = 0.0) -> np.ndarray:
    """
    Compatibility wrapper around the decoherence-owned thermal photon PSD helper.

    Args:
        T_cav (float): Cavity temperature [mK].
        kappa (float): Photon number decay rate of cavity[Hz].
        chi (float): Dispersive shift of qubit [Hz].
        cavity_freq (float): Cavity frequency [Hz].
        PSD_freq (np.ndarray): Frequency array [Hz].
        S0 (float, optional): Background noise [omega^2/Hz]. Defaults to 0.0.

    Returns:
        np.ndarray: Thermal photon number noise PSD [omega^2/Hz].
    """
    from ..decoherence.noise import readout_thermal_photon_noise

    return readout_thermal_photon_noise(
        T_cav=T_cav,
        kappa=kappa,
        chi=chi,
        cavity_freq=cavity_freq,
        psd_freq=PSD_freq,
        S0=S0,
    )


def thermal_photon_noise_fit(
    PSD_freq: np.ndarray,
    PSD: np.ndarray,
    init_guess: Optional[dict] = None,
    T_cav: Optional[float] = None,
    kappa: Optional[float] = None,
    chi: Optional[float] = None,
    S0: Optional[float] = None,
    cavity_freq: float = 6.5e9,
    bounds: Optional[tuple] = None,
    valid_mask: Optional[np.ndarray] = None,
    robust_fit: bool = True
) -> dict:
    """
    Compatibility wrapper around the decoherence-owned thermal photon fit helper.

    Args:
        PSD_freq (np.ndarray): Frequency array [Hz].
        PSD (np.ndarray): Single-sided PSD array of qubit f01 caused by thermal photon noise [omega^2/Hz].
        init_guess (dict, optional): Initial guesses for the free parameters. Keys should be a subset of {'T_cav', 'kappa', 'chi', 'S0'}. Defaults to None.
        T_cav (float, optional): Cavity temperature [mK]. If None, it will be fitted.
        kappa (float, optional): Photon decay rate of cavity [Hz]. If None, it will be fitted.
        chi (float, optional): Dispersive shift of qubit [Hz]. If None, it will be fitted.
        S0 (float, optional): Background noise floor [omega^2/Hz]. If None, it will be fitted.
        cavity_freq (float, optional): Cavity frequency [Hz]. Defaults to 6.5e9.
        bounds (tuple, optional): Optimization bounds. Defaults to None.
        valid_mask (np.ndarray, optional): Boolean array to filter out specific noise peaks. True means keep, False means ignore. Defaults to None.
        robust_fit (bool, optional): Use 'soft_l1' loss function to automatically downweight outliers/peaks. Defaults to True.

    Returns:
        dict: Fitting results including 'params', 'fit_values', 'errors', 'popt', 'pcov', and 'fitted_PSD'.
    """
    from ..decoherence.noise import fit_readout_thermal_photon_noise

    return fit_readout_thermal_photon_noise(
        psd_freq=PSD_freq,
        psd=PSD,
        init_guess=init_guess,
        T_cav=T_cav,
        kappa=kappa,
        chi=chi,
        S0=S0,
        cavity_freq=cavity_freq,
        bounds=bounds,
        valid_mask=valid_mask,
        robust_fit=robust_fit,
    )


