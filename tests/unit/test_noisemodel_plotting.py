import unittest

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from pysuqu.funclib.noisemodel import (
    PSD_MODE_LABELS,
    PSD_MODES,
    compare_psd,
    compare_psd_groups,
    plot_psd,
    plot_psd_groups,
    process_psd,
)


class ProcessPsdTests(unittest.TestCase):
    def test_default_recovers_one_sided_white_noise_density(self):
        frequency = [10.0, 20.0]
        bandwidth = np.array([2.0, 8.0])
        density = 3e-12
        sigma = np.sqrt(density * bandwidth)
        freq, centered = process_psd(frequency, bandwidth, xstddev=sigma, ystddev=sigma)
        _, total = process_psd(
            frequency, bandwidth, "rpwr_psd_onesided", rpwr=2 * sigma**2
        )
        np.testing.assert_array_equal(freq, frequency)
        np.testing.assert_allclose(centered, density, atol=0)
        np.testing.assert_allclose(total, density, atol=0)

    def test_invalid_bandwidth_preserves_alignment_and_legacy_arithmetic(self):
        bandwidth = [2.0, 0.0, -1.0, np.inf, -np.inf, np.nan]
        frequency = np.arange(len(bandwidth))
        fields = dict(xstddev=[2] * 6, ystddev=[0] * 6, rpwr=[4] * 6, rstddev=[2] * 6)
        for mode in PSD_MODES:
            with self.subTest(mode=mode):
                freq, values = process_psd(frequency, bandwidth, mode, **fields)
                np.testing.assert_array_equal(freq, frequency)
                if mode == "rpwr_raw":
                    np.testing.assert_array_equal(values, fields["rpwr"])
                elif mode in ("xy_psd_onesided", "rpwr_psd_onesided"):
                    np.testing.assert_array_equal(values, [1] + [np.nan] * 5)
                else:
                    np.testing.assert_array_equal(values, [2, np.inf, -4, 0, 0, np.nan])

    def test_xy_mode_combines_quadratures_over_bandwidth(self):
        frequency = np.array([1e3, 2e3, 4e3])
        bandwidth = np.array([10.0, 20.0, 40.0])

        freq, values = process_psd(
            frequency,
            bandwidth,
            "xy_stddev2_over_bandwidth",
            xstddev=np.array([1.0, 2.0, 3.0]),
            ystddev=np.array([0.0, 2.0, 4.0]),
        )

        np.testing.assert_array_equal(freq, frequency)
        np.testing.assert_allclose(values, [0.1, 0.4, 0.625])

    def test_mode_specific_fields_and_lengths_are_validated(self):
        with self.assertRaisesRegex(ValueError, "Unknown PSD mode"):
            process_psd([1.0], [1.0], "not_a_mode", rpwr=[1.0])
        with self.assertRaisesRegex(ValueError, "requires xstddev and ystddev"):
            process_psd([1.0, 2.0], [1.0, 1.0], "xy_stddev2_over_bandwidth")
        with self.assertRaisesRegex(ValueError, "same length"):
            process_psd([1.0, 2.0], [1.0], "rpwr_over_bandwidth", rpwr=[1.0, 2.0])
        with self.assertRaisesRegex(ValueError, "requires xstddev and ystddev"):
            process_psd(1, 1, xstddev=1)
        with self.assertRaisesRegex(ValueError, "rpwr"):
            process_psd(1, 1, "rpwr_psd_onesided")
        with self.assertRaisesRegex(ValueError, "length"):
            process_psd([1, 2], [1, 2], "rpwr_psd_onesided", rpwr=1)

    def test_rpwr_and_rstddev_modes(self):
        frequency = np.array([1e3, 2e3])
        bandwidth = np.array([10.0, 20.0])

        _, values = process_psd(
            frequency, bandwidth, "rpwr_over_bandwidth", rpwr=[2.0, 6.0]
        )
        np.testing.assert_allclose(values, [0.2, 0.3])

        _, raw = process_psd(frequency, bandwidth, "rpwr_raw", rpwr=[2.0, 6.0])
        np.testing.assert_allclose(raw, [2.0, 6.0])

        _, r_values = process_psd(
            frequency, bandwidth, "rstddev2_over_bandwidth", rstddev=[2.0, 4.0]
        )
        np.testing.assert_allclose(r_values, [0.4, 0.8])

    def test_compare_psd_reports_relative_error_statistics(self):
        frequency = np.array([0.0, 1e3, 2e3, 3e3])
        psd_a = np.array([1.0, 1.0, 2.0, 4.0])
        psd_b = np.array([1.0, 1.1, 2.0, 4.4])

        comparison = compare_psd(frequency, psd_a, psd_b)

        self.assertEqual(comparison["all"]["points"], 4)
        self.assertEqual(comparison["nonzero_frequency"]["points"], 3)
        # Errors are normalized by the larger of the two traces: 0.1/1.1 and 0.4/4.4.
        self.assertAlmostEqual(
            comparison["nonzero_frequency"]["max_relative_error"], 1.0 / 11.0
        )
        self.assertAlmostEqual(
            comparison["nonzero_frequency"]["median_relative_error"], 1.0 / 11.0
        )

    def test_compare_psd_rejects_mismatched_lengths(self):
        with self.assertRaisesRegex(ValueError, "same length"):
            compare_psd([1.0, 2.0], [1.0], [1.0, 2.0])


class NoiseModelPlottingTests(unittest.TestCase):
    def setUp(self):
        frequency = np.array([100.0, 10.0, 1000.0])
        self.data = {
            "000/dev/sample": {
                "group_id": "000",
                "label": "trace A",
                "freq": frequency,
                "psd": np.array([2.0, 4.0, 1.0]),
                "psd_by_mode": {
                    "xy_stddev2_over_bandwidth": np.array([2.0, 4.0, 1.0]),
                    "rpwr_over_bandwidth": np.array([1.0, 2.0, 0.5]),
                },
            },
            "001/dev/sample": {
                "group_id": "001",
                "label": "trace B",
                "freq": frequency,
                "psd": np.array([3.0, 5.0, 2.0]),
                "psd_by_mode": {
                    "xy_stddev2_over_bandwidth": np.array([3.0, 5.0, 2.0]),
                    "rpwr_over_bandwidth": np.array([1.5, 2.5, 1.0]),
                },
            },
        }

    def tearDown(self):
        plt.close("all")

    def test_plot_psd_defaults_to_one_sided_traces(self):
        traces = {mode: [1.0] for mode in PSD_MODES}
        _, axis = plot_psd([10], traces)
        self.assertEqual(
            [line.get_label() for line in axis.lines],
            [PSD_MODE_LABELS["xy_psd_onesided"], PSD_MODE_LABELS["rpwr_psd_onesided"]],
        )
        self.assertIn("One-sided", axis.get_ylabel())
        _, diagnostic = plot_psd([10], traces, include_legacy=True, include_raw=True)
        self.assertEqual(len(diagnostic.lines), 6)
        _, raw = plot_psd([10], {"rpwr_raw": [2]}, include_raw=True)
        self.assertNotIn("/Hz", raw.get_ylabel())

    def test_group_comparisons_follow_the_selected_normalization(self):
        first, second = self.data.values()
        for item in self.data.values():
            traces = item["psd_by_mode"]
            traces["xy_psd_onesided"] = traces["xy_stddev2_over_bandwidth"] / 2
            traces["rpwr_psd_onesided"] = traces["rpwr_over_bandwidth"] / 2
        first["psd_mode"] = "xy_psd_onesided"
        first["psd"] = first["psd_by_mode"]["xy_psd_onesided"]
        second["psd_mode"] = "xy_stddev2_over_bandwidth"
        _, axes = compare_psd_groups(self.data)
        self.assertIn("One-sided", axes[0, 0].get_ylabel())
        self.assertIn("Historical", axes[1, 0].get_ylabel())
        self.assertTrue(all(len(ax.lines) == 2 for ax in axes[:, 0]))
        with self.assertRaisesRegex(ValueError, "psd_key"):
            plot_psd_groups(self.data)
        _, axis = plot_psd_groups(self.data, psd_key="xy_psd_onesided")
        np.testing.assert_array_equal(axis.lines[0].get_ydata(), [2.0, 1.0, 0.5])

    def test_legacy_groups_accept_none_mode_map(self):
        data = {
            "sample": {
                "freq": [1],
                "psd": [2],
                "psd_by_mode": None,
                "psd_xy": [2],
                "psd_rpwr": [3],
                "psd_rpwr_raw": [6],
            }
        }
        _, axes = compare_psd_groups(data)
        self.assertEqual(len(axes[0, 0].lines), 2)
        _, raw = compare_psd_groups(data, modes="rpwr_raw")
        self.assertNotIn("/Hz", raw[0, 0].get_ylabel())
        _, axis = plot_psd_groups(data)
        self.assertIn("Historical", axis.get_ylabel())
        with self.assertRaisesRegex(ValueError, "unavailable"):
            plot_psd_groups(data, psd_key="xy_psd_onesided")

    def test_only_surviving_psd_lines_constrain_reused_axes(self):
        physical = {"xy_psd_onesided": [1.0]}
        _, axis = plot_psd([10], physical)
        with self.assertRaisesRegex(ValueError, "normalization"):
            plot_psd_groups(self.data, ax=axis)
        self.assertEqual(len(axis.lines), 1)
        axis.clear()
        axis.axhline(1.0)
        plot_psd_groups(self.data, ax=axis)
        with self.assertRaisesRegex(ValueError, "normalization"):
            plot_psd([10], physical, ax=axis, include_legacy=True)
        self.assertEqual(len(axis.lines), 3)
        for line in list(axis.lines)[1:]:
            line.remove()
        plot_psd([10], physical, ax=axis)
        self.assertIn("One-sided", axis.get_ylabel())

    def test_plot_psd_groups_selects_groups_and_uses_labels(self):
        _, axis = plot_psd_groups(self.data, group_ids=["001"])

        self.assertEqual(len(axis.lines), 1)
        self.assertEqual(axis.lines[0].get_label(), "trace B")
        np.testing.assert_array_equal(axis.lines[0].get_xdata(), [10.0, 100.0, 1000.0])

    def test_plot_psd_groups_can_use_a_mode_from_psd_by_mode(self):
        _, axis = plot_psd_groups(
            self.data, group_ids=["000", "001"], psd_key="rpwr_over_bandwidth"
        )

        self.assertEqual(len(axis.lines), 2)
        self.assertEqual(
            {line.get_label() for line in axis.lines}, {"trace A", "trace B"}
        )

    def test_plot_psd_groups_accepts_custom_group_labels(self):
        _, axis = plot_psd_groups(
            self.data, group_labels=["control", "experiment"]
        )

        self.assertEqual(
            [line.get_label() for line in axis.lines], ["control", "experiment"]
        )

    def test_compare_psd_groups_keeps_one_panel_per_group(self):
        _, axes = compare_psd_groups(
            self.data,
            modes=("xy_stddev2_over_bandwidth", "rpwr_over_bandwidth"),
        )

        self.assertEqual(axes.shape, (2, 1))
        self.assertTrue(all(len(axis.lines) == 2 for axis in axes[:, 0]))

    def test_compare_psd_groups_accepts_a_single_mode_string(self):
        _, axes = compare_psd_groups(self.data, modes="xy_stddev2_over_bandwidth")

        self.assertTrue(all(len(axis.lines) == 1 for axis in axes[:, 0]))

    def test_plot_psd_groups_rejects_unknown_group(self):
        with self.assertRaisesRegex(ValueError, "No requested groups found"):
            plot_psd_groups(self.data, group_ids=["999"])

    def test_plot_psd_groups_uses_unique_colors_and_external_legend_for_many_groups(self):
        data = {
            f"{index:03d}/dev/sample": {
                "group_id": f"{index:03d}",
                "label": f"group-{index:03d}",
                "freq": self.data["000/dev/sample"]["freq"],
                "psd": self.data["000/dev/sample"]["psd"] * (index + 1),
            }
            for index in range(13)
        }

        _, axis = plot_psd_groups(data)

        colors = [line.get_color() for line in axis.lines]
        self.assertEqual(len(colors), 13)
        self.assertEqual(len(set(colors)), 13)
        legend = axis.get_legend()
        self.assertIsNotNone(legend)
        legend_bbox = legend.get_bbox_to_anchor().transformed(axis.transAxes.inverted())
        self.assertGreater(legend_bbox.x0, 1.0)

    def test_plot_psd_groups_uses_a_continuous_palette_after_tab20_capacity(self):
        data = {
            f"{index:03d}/dev/sample": {
                "group_id": f"{index:03d}",
                "label": f"group-{index:03d}",
                "freq": self.data["000/dev/sample"]["freq"],
                "psd": self.data["000/dev/sample"]["psd"] * (index + 1),
            }
            for index in range(25)
        }

        _, axis = plot_psd_groups(data)

        colors = [line.get_color() for line in axis.lines]
        self.assertEqual(len(colors), 25)
        self.assertEqual(len(set(colors)), 25)

    def test_plot_psd_groups_accepts_custom_colors_and_can_hide_legend(self):
        _, axis = plot_psd_groups(
            self.data,
            colors=("black", "magenta"),
            legend=False,
        )

        self.assertEqual([line.get_color() for line in axis.lines], ["black", "magenta"])
        self.assertIsNone(axis.get_legend())


if __name__ == "__main__":
    unittest.main()
