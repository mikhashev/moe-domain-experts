"""Roles and windows of texts.py on a synthetic draw.

    python -m unittest discover train/tests
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import texts  # noqa: E402

SPLITS = ["discovery"] * 4 + ["validation"] * 2 + ["test"] * 2
SPLITS += ["unused"] * 3


def draw():
    """two domains; keys given out of order on purpose"""
    out = {}
    for d in ("a", "b"):
        rows = []
        for i, sp in enumerate(SPLITS):
            rows.append({"split": sp, "group": f"{d}-{i}",
                         "representative": i, "title": f"T{i}",
                         "key": f"{len(SPLITS) - i:03d}"})
        out[d] = rows
    return out


class Roles(unittest.TestCase):
    def setUp(self):
        self.r = texts.roles(draw(), "a", ["a", "b"], 2, 1)

    def groups(self, role):
        return [x["group"] for x in self.r[role]]

    def test_held_out_are_first_in_key_order(self):
        # key order is the reverse of the index order here
        self.assertEqual(self.groups("held_out_domain"), ["a-10", "a-9"])
        self.assertEqual(self.groups("held_out_other"), ["b-3"])

    def test_no_validation_or_test_in_any_role(self):
        for role in texts.ROLES:
            for x in self.r[role]:
                self.assertIn(x["split"], ("discovery", "unused"))

    def test_roles_do_not_overlap_and_cover_training_splits(self):
        seen = [g for role in texts.ROLES for g in self.groups(role)]
        self.assertEqual(len(seen), len(set(seen)))
        want = {f"{d}-{i}" for d in "ab" for i, sp in enumerate(SPLITS)
                if sp in ("discovery", "unused")}
        self.assertEqual(set(seen), want)

    def test_domain_text_is_not_kl_text(self):
        self.assertTrue(all(g.startswith("a-")
                            for g in self.groups("train_domain")))
        self.assertTrue(all(g.startswith("b-")
                            for g in self.groups("train_kl")))

    def test_too_few_unused_is_refused(self):
        with self.assertRaises(SystemExit):
            texts.roles(draw(), "a", ["a", "b"], 4, 1)


class Cut(unittest.TestCase):
    def test_consecutive_and_remainder_dropped(self):
        ids = list(range(10))
        self.assertEqual(texts.cut(ids, 4), [[0, 1, 2, 3], [4, 5, 6, 7]])
        self.assertEqual(texts.cut(ids[:3], 4), [])
        self.assertEqual(texts.cut(ids[:8], 4), [[0, 1, 2, 3],
                                                 [4, 5, 6, 7]])


if __name__ == "__main__":
    unittest.main()
