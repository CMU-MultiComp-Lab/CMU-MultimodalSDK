import unittest

from mmsdk import mmdatasdk


class TestUnifyIDs(unittest.TestCase):
    def test_unify_removes_only_the_missing_video(self):
        # All three IDs occur in the CMU-MOSEI and POM training folds.
        dataset = mmdatasdk.mmdataset({"audio": "audio", "words": "words"})
        dataset["audio"].data = {"25522": {}, "255224": {}, "255226": {}}
        dataset["words"].data = {"255224[0]": {}, "255226[0]": {}, "255226[1]": {}}

        dataset.unify()

        self.assertEqual(set(dataset["audio"].keys()), {"255224", "255226"})
        self.assertEqual(set(dataset["words"].keys()), {"255224[0]", "255226[0]", "255226[1]"})

    def test_purge_observes_segment_boundaries(self):
        dataset = mmdatasdk.mmdataset({"words": "words"})
        seq = dataset["words"]
        seq.data = {"clip": {}, "clip[0]": {}, "clip[1]": {}, "clip2": {}, "clip2[0]": {}}
        dataset.remove_id("clip", purge=False)
        self.assertEqual(set(seq.keys()), {"clip[0]", "clip[1]", "clip2", "clip2[0]"})
        dataset.remove_id("clip", purge=True)
        self.assertEqual(set(seq.keys()), {"clip2", "clip2[0]"})
