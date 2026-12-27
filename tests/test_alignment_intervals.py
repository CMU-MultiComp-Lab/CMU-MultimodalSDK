import unittest

import numpy as np

from mmsdk import mmdatasdk


class TestAlignmentIntervals(unittest.TestCase):
    def test_nested_intervals_keep_their_features_and_order(self):
        dataset = mmdatasdk.mmdataset({"labels": "labels", "frames": "frames"})
        dataset["labels"]["clip"] = {
            "intervals": np.array([[5., 6.], [12., 13.]]),
            "features": np.array([[1.], [2.]]),
        }
        # The earliest interval extends past several later ones. Two rows
        # touch the query without overlapping it and two have equal starts.
        dataset["frames"]["clip"] = {
            "intervals": np.array([
                [5.5, 7.], [4., 5.], [1., 2.], [0., 10.],
                [3., 4.], [5.5, 5.75], [6., 7.], [5.1, 5.1],
            ]),
            "features": np.arange(8).reshape(8, 1),
        }

        dataset.align("labels")

        self.assertEqual(set(dataset["frames"].keys()), {"clip[0]"})
        result = dataset["frames"]["clip[0]"]
        np.testing.assert_array_equal(result["features"], [[3], [0], [5]])
        np.testing.assert_array_equal(result["intervals"], [[5., 6.], [5.5, 6.], [5.5, 5.75]])
