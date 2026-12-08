import tempfile
from pathlib import Path
import unittest
import numpy as np
from src.search import visibility,feasible_regions


class SearchTests(unittest.TestCase):
    def test_shared_voxel_origin_and_cache(self):
        points=[np.array([[.1,.1,.1],[1.1,.1,.1]]),np.array([[.2,.2,.2],[2.1,.1,.1]])]
        with tempfile.TemporaryDirectory() as temp:
            args=(points,np.zeros(3),1.,Path(temp),'version-a')
            _,sets,universe,bits,overlap,_=visibility(*args)
            self.assertEqual(len(universe),3)
            self.assertEqual(len(np.intersect1d(sets[0],sets[1])),1)
            self.assertAlmostEqual(overlap[0,1],1/3)
            second=visibility(*args)
            np.testing.assert_array_equal(overlap,second[4])
            self.assertEqual(bits,second[3])

    def test_actual_local_counts_and_absent_region(self):
        config=dict(epsilon_O=.02,epsilon_C=.03,min_matches_per_N=10)
        stats={n:dict(O_mean=np.full(10,.2),C=np.full(10,.6)) for n in [2,4,8,16]}
        result,_,_=feasible_regions(stats,config)
        self.assertTrue(result['sufficient'])
        self.assertEqual(result['max_min_count'],10)
        stats[2]['C'][:]=.1
        result,_,_=feasible_regions(stats,config)
        self.assertFalse(result['sufficient'])
        self.assertEqual(result['max_min_count'],0)


if __name__=='__main__':unittest.main()
