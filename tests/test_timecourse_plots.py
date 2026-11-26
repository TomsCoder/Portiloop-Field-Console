# Portiloop Field Console
# Author: Thomas M.D. Augereau (ORCID 0000-0001-6175-674X)
#         CLASP (Coffey Lab; PI: Emily B.J. Coffey), Concordia University
# Copyright (c) 2026 Thomas M.D. Augereau
# Developed with AI-assisted code generation; reviewed and validated by the
# author during pilot data collection.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Check stack geometry and reciprocal ratio scaling, including missing data."""

import unittest

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from tmda_pav.analysis.timecourse_plots import plot_band_areas, plot_power_ratio


class TimecoursePlotTests(unittest.TestCase):
    def axis(self):
        figure = Figure()
        FigureCanvasAgg(figure)
        return figure.subplots()

    def test_stacks_have_correct_band_thickness_and_leave_full_rejected_window_blank(self):
        axis = self.axis()
        areas = plot_band_areas(axis, [0, 1, 2], [1, 2, 3],
                                [[1, 2], [np.nan, np.nan], [2, 4]],
                                {"theta": (4, 8), "alpha": (8, 13)})
        self.assertEqual(len(areas), 2)
        for area in areas:
            spans = [(path.vertices[:, 0].min(), path.vertices[:, 0].max()) for path in area.get_paths()]
            self.assertEqual(spans, [(0, 1), (2, 3)])
        self.assertEqual(areas[0].get_paths()[0].vertices[:, 1].max(), 1)
        self.assertEqual(areas[1].get_paths()[0].vertices[:, 1].min(), 1)
        self.assertEqual(areas[1].get_paths()[0].vertices[:, 1].max(), 3)

    def test_band_above_nyquist_does_not_hide_usable_bands_or_look_like_zero(self):
        axis = self.axis()
        areas = plot_band_areas(axis, [0, 1], [1, 2], [[2, np.nan], [3, np.nan]],
                                {"alpha": (8, 13), "gamma": (30, 55)})
        self.assertEqual(len(areas), 1)
        self.assertIn("Unavailable: Gamma", [text.get_text() for text in axis.texts])

    def test_adjacent_estimates_form_continuous_lines_and_filled_areas(self):
        axis = self.axis()
        areas = plot_band_areas(axis, [0, 1, 2], [1, 2, 3], [[1, 2], [2, 4], [3, 6]],
                                {"theta": (4, 8), "alpha": (8, 13)})
        self.assertTrue(all(len(area.get_paths()) == 1 for area in areas))
        np.testing.assert_allclose(axis.lines[0].get_xdata()[:-1], [0, .5, 1.5, 2.5, 3])
        np.testing.assert_allclose(axis.lines[0].get_ydata()[:-1], [1, 1, 2, 3, 3])
        np.testing.assert_allclose(axis.lines[1].get_ydata()[:-1], [3, 3, 6, 9, 9])

    def test_resumed_segments_remain_separate_even_if_window_edges_touch(self):
        axis = self.axis()
        areas = plot_band_areas(axis, [0, 1], [1, 2], [[1, 2], [2, 4]],
                                {"theta": (4, 8), "alpha": (8, 13)}, break_before=[False, True])
        self.assertTrue(all(len(area.get_paths()) == 2 for area in areas))

    def test_missing_band_in_one_window_leaves_gap_in_whole_stack(self):
        axis = self.axis()
        areas = plot_band_areas(axis, [0, 1, 4], [1, 2, 5], [[1, 2], [1, np.nan], [1, 2]],
                                {"theta": (4, 8), "alpha": (8, 13)})
        for area in areas:
            spans = [(path.vertices[:, 0].min(), path.vertices[:, 0].max()) for path in area.get_paths()]
            self.assertEqual(spans, [(0, 1), (4, 5)])

    def test_power_ratio_uses_equal_visual_distances_above_and_below_one(self):
        axis = self.axis()
        plot_power_ratio(axis, [0, 1, 2], [1, 2, 3], [.125, 1, 8])
        self.assertEqual(axis.get_yscale(), "log")
        np.testing.assert_allclose(axis.get_ylim(), [.125, 8])
        transformed = axis.yaxis.get_transform().transform([.5, 1, 2])
        self.assertAlmostEqual(transformed[1] - transformed[0], transformed[2] - transformed[1])
        self.assertIn(1, axis.get_yticks())

    def test_missing_and_zero_ratios_do_not_become_unity(self):
        axis = self.axis()
        ratios = np.array([np.nan, 0, 2])
        plot_power_ratio(axis, [0, 1, 2], [1, 2, 3], ratios)
        np.testing.assert_allclose(axis.lines[0].get_xdata()[:-1], [2, 2.5, 3])
        np.testing.assert_allclose(axis.lines[0].get_ydata()[:-1], [2, 2, 2])
        self.assertEqual(len(axis.collections), 1)
        self.assertIn("Zero ratios: triangles at lower edge", [text.get_text() for text in axis.texts])
        self.assertTrue(np.isnan(ratios[0]))
        self.assertEqual(ratios[1], 0)

    def test_no_ratio_values_still_has_positive_reciprocal_limits(self):
        axis = self.axis()
        plot_power_ratio(axis, [], [], [])
        np.testing.assert_allclose(axis.get_ylim(), [.5, 2])


if __name__ == "__main__":
    unittest.main()
