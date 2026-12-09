# Getting Started

This guide is for users who want to install `pysuqu`, import the public API,
and run a minimal simulation example.

## Install

For most users, install the published package from PyPI:

```bash
pip install pysuqu
```

Python 3.9 or newer and QuTiP 5 are required. Native wheels include the optional
C++ propagation backend; the platform-independent wheel runs with QuTiP alone.
See [propagation backends](propagation-backends.md) for source-build instructions.

If you want the latest repository version for development:

```bash
git clone https://github.com/znb888/pysuqu.git
cd pysuqu
pip install -r requirements.txt
pip install -e .
```

If you want build artifacts as part of release validation:

```bash
python -m build
```

## Recommended Imports

For qubit modeling, prefer package-level imports:

```python
from pysuqu.qubit import (
    AbstractQubit,
    ParameterizedQubit,
    GroundedTransmon,
    FloatingTransmon,
    QCRFGRModel,
    FGF1V1Coupling,
    FGF2V7Coupling,
    HamiltonianEvo,
    Phi0,
    pi,
)
```

For decoherence analysis, prefer:

```python
from pysuqu.decoherence import (
    Decoherence,
    ElectronicNoise,
    NoiseFitResult,
    NoisePipelineStage,
    T1Result,
    TphiResult,
    ZNoiseDecoherence,
    XYNoiseDecoherence,
    RNoiseDecoherence,
)
```

For waveform and transmission-chain simulation, the same stable package entry
exports the scheduling, stage, Touchstone, and propagation APIs:

```python
from pysuqu.qubit import (
    AttenuatorStage,
    ChannelSchedule,
    TouchstoneStage,
    TransmissionChain,
    WaveformGenerator,
)
```

## Experimental / Compatibility Boundary

- Prefer the stable package exports under `pysuqu.qubit` for normal work.
- Exploratory placeholder surfaces live under `pysuqu.qubit.experimental`.
- Retained legacy placeholders now raise `QubitFeatureBoundaryError` so the
  boundary fails explicitly instead of looking like a partial implementation.
- Standard single-qubit, multi-qubit, and decoherence workflows should not
  need anything from the experimental module.

## Minimal Example

```python
import numpy as np

from pysuqu.qubit import AbstractQubit
from pysuqu.decoherence import ZNoiseDecoherence

qubit = AbstractQubit(
    frequency=5e9,
    anharmonicity=-250e6,
    frequency_max=6e9,
    qubit_type="Transmon",
    energy_trunc_level=12,
)

energies = qubit.get_energylevel()
print(energies[:3])

psd_freq = np.logspace(-4, 8, 100000)
psd_s = 5e-16 / psd_freq + 4e-21

result = ZNoiseDecoherence(
    psd_freq=psd_freq,
    psd_S=psd_s,
    qubit_freq=5e9,
    qubit_anharm=-250e6,
).cal_tphi2(method="cal", idle_freq=5e9, is_print=False)

print(result)
```

## Qubit Population Temperature

Convert an excited-state probability and transition frequency to an effective
two-level temperature:

```python
from pysuqu.funclib.noisemodel import excited_population_to_temperature

temperature_k = excited_population_to_temperature(0.01, frequency_hz=5e9)
```

The function accepts broadcastable arrays and uses the exact ratio
`T = h*f / (k_B*log((1-p_e)/p_e))`. Pass the excited-state probability;
convert a ground-state probability with `p_e = 1 - p_g` first. Equal
populations give infinity, and inverted populations give negative effective
temperatures. This population temperature can differ from any individual
bath temperature when several loss channels contribute.

`thermal_photon`, `temp2nbar`, `nbar2temp`, and the population-temperature
helper live in `pysuqu.funclib.noisemodel`; they are also exported from
`pysuqu.funclib`. `mathlib` contains numerical helpers without thermal constants.

For `XYNoiseDecoherence.cal_thermal_exitation(T1=...)`, measured T1 is the
population-relaxation time in microseconds: `1/T1 = Gamma_up + Gamma_down_total`.
The total excitation estimate is `Gamma_up*T1` after converting T1 to seconds.
Omitting T1 uses the computed XY-only rates for both returned probabilities.

## Units

- Use SI units for inputs unless an API explicitly documents otherwise.
- Frequency parameters are typically provided in `Hz`.
- Public docs and printed summaries may also display `GHz`, `MHz`, `s`, or
  `us` for readability.

## Repository Policy

The `demo/` notebooks use reproducible synthetic inputs and include their model
assumptions alongside the examples.

## Public Demo Notebooks

- [../../demo/README.md](../../demo/README.md) for the public notebook index
- [../../demo/demo_01_single_qubit_basics.ipynb](../../demo/demo_01_single_qubit_basics.ipynb)
- [../../demo/demo_02_decoherence.ipynb](../../demo/demo_02_decoherence.ipynb)
- [../../demo/demo_03_waveform_and_gate_basics.ipynb](../../demo/demo_03_waveform_and_gate_basics.ipynb)
- [../../demo/demo_04_dynamic_simulation.ipynb](../../demo/demo_04_dynamic_simulation.ipynb)
- [../../demo/demo_05_transmission_chain_touchstone.ipynb](../../demo/demo_05_transmission_chain_touchstone.ipynb)
- [../../demo/demo_06_native_propagation.ipynb](../../demo/demo_06_native_propagation.ipynb)

## Next References

- [../architecture/module-map.md](../architecture/module-map.md)
- [../architecture/refactor-status.md](../architecture/refactor-status.md)
- [code-style.md](code-style.md)
- [transmission-chains.md](transmission-chains.md)
- [propagation-backends.md](propagation-backends.md)

