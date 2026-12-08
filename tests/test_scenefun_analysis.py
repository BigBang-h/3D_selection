import itertools
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.geometry import overlap_matrix
from src.scenefun_analysis import analyze_surface_case, surface_conditional_contrast


class SceneFunSurfaceAnalysisTests(unittest.TestCase):
    def config(self):
        return dict(seed=1, epsilon_O=.02, epsilon_C=.03, min_matches_per_N=1,
                    repeats=3, connectivity_thresholds=[0., .01], tolerance_sensitivity=False)

    def test_fixed_reference_denominator_is_not_candidate_union(self):
        bits = [0b0011, 0b0110, 0b1100, 0b1001]
        poses = np.repeat(np.eye(4)[None], 4, axis=0)
        poses[:, 0, 3] = np.arange(4)
        combos = {2: np.asarray(list(itertools.combinations(range(4), 2)))}
        metadata = dict(frames=[dict(rgb_id=f"frame_{i}") for i in range(4)], cache_key="test")
        with tempfile.TemporaryDirectory() as directory:
            stats, summary = analyze_surface_case("synthetic", combos, overlap_matrix(bits), bits,
                                                   10, poses, metadata, self.config(), Path(directory))
            # The first pair sees three elements; all candidates see only four.
            self.assertAlmostEqual(stats[2]["C"][0], .3)
            self.assertEqual(summary["reference_count"], 10)
            self.assertAlmostEqual(summary["candidate_union_coverage"], .4)
            self.assertTrue((Path(directory)/"summary.json").is_file())
            with np.load(Path(directory)/"combination_stats_N2.npz") as saved:
                self.assertEqual(int(saved["reference_count"]), 10)

    def test_contrast_levels_never_reuse_combinations_with_overlapping_bands(self):
        base = np.asarray(list(itertools.combinations(range(6), 3)))
        # Duplicate input rows exercise canonical combination identity too.
        combos = np.vstack((base, base[:5]))
        varied = np.linspace(.1, .15, len(base))
        values = np.r_[varied, varied[:5]]
        stats = dict(O_mean=values, C=np.full(len(combos), .5))
        contrast = surface_conditional_contrast(combos, stats, self.config(), "O_mean")
        self.assertIsNotNone(contrast)
        keys = [tuple(combos[index]) for index in contrast["indices"]]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertTrue(contrast["nominal_neighborhoods_overlap"])
        self.assertEqual(contrast["status"], "weak_contrast")
        self.assertTrue(all(level["max_fixed_residual"] <= .03+1e-12 for level in contrast["levels"]))

    def test_bimodal_values_are_reported_as_two_levels(self):
        combos = np.asarray(list(itertools.combinations(range(6), 3)))
        stats = dict(O_mean=np.r_[np.full(10, .1), np.full(10, .7)], C=np.full(20, .5))
        contrast = surface_conditional_contrast(combos, stats, self.config(), "O_mean")
        self.assertEqual([level["level"] for level in contrast["levels"]], ["low", "high"])
        self.assertEqual(contrast["status"], "two_level_separated")
        self.assertFalse(contrast["sufficient"])
        self.assertTrue(contrast["found"])


if __name__ == "__main__":
    unittest.main()
