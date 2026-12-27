import unittest

import numpy as np

from mmsdk import mmdatasdk


def entry(start, end, value):
    return {"intervals": np.array([[start, end]], dtype=float),
            "features": np.array([[value]], dtype=float)}


class TestTransformCopy(unittest.TestCase):
    def test_align_copy_does_not_purge_the_input(self):
        data = mmdatasdk.mmdataset({"ref": "ref", "audio": "audio"})
        data["ref"]["shared"] = entry(1, 3, 10)
        data["ref"]["missing"] = entry(0, 1, 20)
        data["audio"]["shared"] = entry(0, 2, 30)

        aligned = data.align("ref", replace=False)

        self.assertEqual(set(data["ref"].keys()), {"shared", "missing"})
        for name in data.keys():
            self.assertEqual(set(aligned[name].keys()), {"shared[0]"})
            self.assertEqual(aligned[name].metadata, data[name].metadata)
            self.assertIsNot(aligned[name].metadata, data[name].metadata)
        np.testing.assert_array_equal(aligned["audio"]["shared[0]"]["intervals"], [[1, 2]])

        aligned["ref"]["shared[0]"]["intervals"][0, 0] = 8
        aligned["ref"]["shared[0]"]["features"][0, 0] = 100
        np.testing.assert_array_equal(data["ref"]["shared"]["intervals"], [[1, 3]])
        np.testing.assert_array_equal(data["ref"]["shared"]["features"], [[10]])

    def test_revert_copy_does_not_drop_unshared_segments_from_input(self):
        data = mmdatasdk.mmdataset({"ref": "ref", "audio": "audio"})
        data["ref"]["clip[0]"] = entry(0, 1, 10)
        data["ref"]["clip[1]"] = entry(1, 2, 20)
        data["audio"]["clip[0]"] = entry(0, 1, 30)

        reverted = data.revert(replace=False)

        self.assertEqual(set(data["ref"].keys()), {"clip[0]", "clip[1]"})
        self.assertEqual(set(reverted["ref"].keys()), {"clip"})
        np.testing.assert_array_equal(reverted["ref"]["clip"]["features"], [[10]])
        reverted["ref"]["clip"]["features"][0, 0] = 100
        np.testing.assert_array_equal(data["ref"]["clip[0]"]["features"], [[10]])

    def test_default_still_transforms_in_place(self):
        data = mmdatasdk.mmdataset({"ref": "ref", "audio": "audio"})
        data["ref"]["clip"] = entry(1, 2, 10)
        data["audio"]["clip"] = entry(0, 3, 20)
        self.assertIsNone(data.align("ref"))
        self.assertEqual(set(data["ref"].keys()), {"clip[0]"})
        self.assertIsNone(data.revert())
        self.assertEqual(set(data["ref"].keys()), {"clip"})
