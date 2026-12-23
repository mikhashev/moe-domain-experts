"""The common-mask list on synthetic windows. python -m unittest discover map/tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import common
from record import FIRST_COUNTED


def window(counted_ids):
    return {"ids": [9] * FIRST_COUNTED + counted_ids + [7] * (common.ROUTED - FIRST_COUNTED - len(counted_ids)) + [8]}


class Common(unittest.TestCase):
    def test_counts_only_counted_positions_and_skips_special(self):
        w = window([1, 1, 2, 3, 3, 3])
        ids, counts, positions = common.common([w], special={7}, size=3)
        self.assertEqual(ids, [3, 1, 2])          # 9 (context) and 8 (position 1023) are not counted, 7 is special
        self.assertEqual(counts, [3, 2, 1])
        self.assertEqual(positions, 6)

    def test_ties_by_token_id(self):
        ids, _, _ = common.common([window([5, 4, 6, 4, 5, 6])], special={7}, size=2)
        self.assertEqual(ids, [4, 5])

    def test_over_windows(self):
        ids, counts, _ = common.common([window([2, 2]), window([3, 3, 3])], special={7}, size=2)
        self.assertEqual((ids, counts), ([3, 2], [3, 2]))


if __name__ == "__main__":
    unittest.main()
