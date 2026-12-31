import unittest
from pathlib import Path

import numpy as np

from research.faulkner_data import (CausalPreprocess, Recording, local_coords, median_filter,
                                     survey_to_world, temporal_indices)


class FaulknerSensingTests(unittest.TestCase):
    def test_paper_filter_lookahead_and_causal_transform_prefix(self):
        x = np.arange(10,dtype=float)[:,None,None] * np.ones((1,8,8))
        x[7:,0,0] += 14.
        changed = x.copy()
        changed[6:] += np.arange(64).reshape(8,8)
        paper = median_filter(x,paper=True)
        self.assertEqual(paper[4,0,0],3.5)
        model=CausalPreprocess.fit(x[:4])
        np.testing.assert_array_equal(model.apply(x)[:6],model.apply(changed)[:6])

    def test_survey_relative_transform_roundtrips_with_yaw(self):
        points=np.array([[.25,1.3],[2.5,4.2],[-1.88,2.1]])
        basis=np.array([[0.,-1.],[1.,0.]])
        center=np.array([.3,1.44])
        relative=local_coords(points,center,2.7,basis)
        np.testing.assert_allclose(survey_to_world(relative,center,2.7,basis),points,atol=1e-12)

    def test_history_does_not_cross_acquisition_break_or_look_ahead(self):
        recording=Recording('fixture',Path('fixture'),np.zeros((5,8,8)),np.zeros(5),
                            np.zeros((5,2)),np.array([0.,.1,.2,1.2,1.3]),np.arange(5))
        history=temporal_indices(recording,3)
        np.testing.assert_array_equal(history,[[0,0,0],[0,0,1],[0,1,2],[3,3,3],[3,3,4]])


if __name__ == '__main__':
    unittest.main()
