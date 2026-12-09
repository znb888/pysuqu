import unittest

import numpy as np
from scipy.constants import Boltzmann, h
from scipy.special import expit

from pysuqu.funclib.noisemodel import excited_population_to_temperature


class QubitEffectiveTemperatureTests(unittest.TestCase):
    def test_thermal_helpers_belong_to_noisemodel(self):
        from pysuqu.funclib import mathlib, noisemodel
        from pysuqu import funclib
        for name in ('excited_population_to_temperature', 'thermal_photon', 'temp2nbar', 'nbar2temp'):
            self.assertEqual(getattr(noisemodel, name).__module__, noisemodel.__name__)
            self.assertIs(getattr(funclib, name), getattr(noisemodel, name))
            self.assertFalse(hasattr(mathlib, name))
        self.assertFalse(hasattr(mathlib, 'kb'))
        self.assertFalse(hasattr(mathlib, 'Boltzmann'))

    def test_recovers_two_level_boltzmann_temperatures(self):
        temperature = np.array([0.020, 0.050, 0.100, 0.300])
        frequency = 5.0e9
        population = expit(-h * frequency / (Boltzmann * temperature))
        np.testing.assert_allclose(
            excited_population_to_temperature(population, frequency), temperature,
            rtol=2e-14,
        )

    def test_uses_population_ratio_rather_than_dilute_approximation(self):
        self.assertIsInstance(excited_population_to_temperature(0.25, 5e9), float)
        self.assertAlmostEqual(
            excited_population_to_temperature(0.25, 5e9),
            h * 5e9 / (Boltzmann * np.log(3)),
        )

    def test_broadcasts_frequency_and_population(self):
        result = excited_population_to_temperature([[0.01], [0.1]], [4e9, 6e9])
        self.assertEqual(result.shape, (2, 2))
        np.testing.assert_allclose(result[:, 1], 1.5 * result[:, 0])

    def test_limits_and_population_inversion_without_runtime_warnings(self):
        with np.errstate(all='raise'):
            result = excited_population_to_temperature([0, 0.25, 0.5, 0.75, 1], 5e9)
        self.assertEqual(result[0], 0.0)
        self.assertTrue(np.isposinf(result[2]))
        self.assertAlmostEqual(result[1], -result[3])
        self.assertEqual(result[4], 0.0)
        self.assertTrue(np.signbit(result[4]))

    def test_very_small_probability_remains_finite(self):
        self.assertTrue(np.isfinite(excited_population_to_temperature(1e-300, 5e9)))

    def test_invalid_probability_is_rejected(self):
        for population in [-0.01, 1.01, np.nan, np.inf]:
            with self.subTest(population=population), self.assertRaises(ValueError):
                excited_population_to_temperature(population, 5e9)

    def test_invalid_frequency_is_rejected(self):
        for frequency in [0, -5e9, np.nan, np.inf]:
            with self.subTest(frequency=frequency), self.assertRaises(ValueError):
                excited_population_to_temperature(0.01, frequency)


if __name__ == '__main__':
    unittest.main()
