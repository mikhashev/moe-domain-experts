"""The draw on synthetic groups. python -m unittest discover map/tests"""
import hashlib
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import draw


def groups(n, domain="a", start=1):
    return [{"id": f"{domain}-{i}", "domain": domain, "representative": start + i, "title": f"T{i}"} for i in range(n)]


class Draw(unittest.TestCase):
    def test_sizes_and_unused(self):
        r = draw.draw(groups(50), "42")["a"]
        self.assertEqual([sum(x["split"] == s for x in r) for s in ("discovery", "validation", "test", "unused")], [12, 16, 16, 6])

    def test_order_is_the_key_and_not_the_input_order(self):
        g = groups(46)
        shuffled = g[:]
        random.Random(1).shuffle(shuffled)
        self.assertEqual(draw.draw(g, "42"), draw.draw(shuffled, "42"))
        keys = [x["key"] for x in draw.draw(g, "42")["a"]]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(keys[0], min(hashlib.sha256(f"42:a:{x['representative']}".encode()).hexdigest() for x in g))

    def test_seed_matters(self):
        self.assertNotEqual(draw.draw(groups(46), "42"), draw.draw(groups(46), "43"))

    def test_domains_apart(self):
        r = draw.draw(groups(44, "a") + groups(45, "b", 1000), "42")
        self.assertEqual(sorted(r), ["a", "b"])
        self.assertTrue(all(x["representative"] >= 1000 for x in r["b"]))

    def test_too_few(self):
        with self.assertRaises(SystemExit):
            draw.draw(groups(43), "42")


if __name__ == "__main__":
    unittest.main()
