import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from src.geometry import backproject,transform,pack_visibility,overlap_matrix,union_count,components,pair_geometry,maximum_spanning_tree


class GeometryTests(unittest.TestCase):
    def test_pinhole_and_world_transform(self):
        depth=np.array([[2.,0.],[0.,4.]])
        p=backproject(depth,[2.,2.,0.,0.])
        np.testing.assert_allclose(p,[[0,0,2],[2,2,4]])
        pose=np.eye(4);pose[:3,:3]=Rotation.from_euler('z',90,degrees=True).as_matrix();pose[:3,3]=[1,2,3]
        np.testing.assert_allclose(transform(p,pose),[[1,2,5],[-1,4,7]],atol=1e-6)
        np.testing.assert_allclose(transform(transform(p,pose),np.linalg.inv(pose)),p,atol=1e-6)

    def test_sets_and_coverage(self):
        universe,bits=pack_visibility([np.array([1,2,3]),np.array([2,3,4]),np.array([9])])
        self.assertEqual(len(universe),5)
        self.assertAlmostEqual(overlap_matrix(bits)[0,1],.5)
        self.assertEqual(union_count([0,1],bits),4)
        self.assertEqual(union_count([0,1,2],bits),5)

    def test_graph_thresholds(self):
        a=np.array([[1,.1,0],[.1,1,.01],[0,.01,1]])
        self.assertEqual(components(a,0),1)
        self.assertEqual(components(a,.01),2)
        self.assertEqual(components(a,.1),3)
        np.testing.assert_allclose(sorted(maximum_spanning_tree(a)),[.01,.1])

    def test_baseline_and_rotation(self):
        poses=np.repeat(np.eye(4)[None],2,axis=0)
        poses[1,:3,:3]=Rotation.from_euler('y',90,degrees=True).as_matrix()
        poses[1,:3,3]=[3,4,0]
        baseline,rot=pair_geometry(poses)
        self.assertEqual(baseline[0,1],5)
        self.assertAlmostEqual(rot[0,1],90)


if __name__=='__main__':unittest.main()
