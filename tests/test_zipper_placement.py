import unittest
import numpy as np
from tools.zipper_placement import coverage


class ZipperPlacement(unittest.TestCase):
    def test_counts_only_pixels_under_the_target_at_strict_cutoffs(self):
        frame = np.array([[0, 179, 180], [210, 239, 240]], dtype=np.uint8)
        mask = np.array([[False, True, True], [True, True, True]])
        self.assertEqual(coverage(frame, mask), [0.2, 0.4, 0.8])
        with self.assertRaises(ValueError):
            coverage(frame, np.zeros_like(mask))
        with self.assertRaises(ValueError):
            coverage(frame, mask.T)
