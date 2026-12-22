"""The dump contract on synthetic dumps: a good one passes, every kind of damage fails. python -m unittest discover map/tests"""
import os
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import dump

LAYERS, ROUTED = 3, 10


def bf16(x):
    return (np.asarray(x, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def record(layer, pos, t, hidden=0, ids=None, w=None):
    ids = np.tile(np.arange(8, dtype=np.uint16), (t, 1)) if ids is None else np.asarray(ids, np.uint16)
    w = np.full((t, 8), 0.125, np.float32) if w is None else np.asarray(w, np.float32)
    return struct.pack("<4i", layer, pos, t, hidden) + ids.tobytes() + bf16(w).tobytes()


def good(chunks=(10,)):
    out, pos = b"", 0
    for l in range(LAYERS):
        pos = 0
        for t in chunks:
            out += record(l, pos, t)
            pos += t
    return out


class DumpContract(unittest.TestCase):
    def check(self, data):
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(data)
        try:
            return dump.parse(f.name, LAYERS, ROUTED)
        finally:
            os.unlink(f.name)

    def fails(self, data, words):
        with self.assertRaises(dump.DumpError) as c:
            self.check(data)
        self.assertIn(words, str(c.exception))

    def test_good_one_chunk(self):
        ids, w = self.check(good())
        self.assertEqual(ids.shape, (LAYERS, ROUTED, 8))
        self.assertTrue(np.allclose(w.sum(2), 1))

    def test_good_several_chunks(self):
        self.check(good((4, 6)))

    def test_empty(self):
        self.fails(b"", "empty")

    def test_cut_header(self):
        self.fails(good() + b"\x01\x00\x00\x00", "header is cut")

    def test_cut_record(self):
        self.fails(good()[:-5], "cut")

    def test_trailing_bytes(self):
        self.fails(good() + b"\x00\x00", "cut")

    def test_hidden_payload(self):
        self.fails(good() + record(0, 0, 1, hidden=1), "has_hidden")

    def test_missing_position(self):
        out = b"".join(record(l, 0, 9) for l in range(LAYERS))
        self.fails(out, "missing")

    def test_missing_layer(self):
        out = b"".join(record(l, 0, 10) for l in range(LAYERS - 1))
        self.fails(out, "missing")

    def test_duplicate(self):
        self.fails(good() + record(1, 3, 1), "twice")

    def test_wrong_layer(self):
        self.fails(good() + record(LAYERS, 0, 1), "layer")

    def test_beyond_routed(self):
        self.fails(good() + record(0, ROUTED - 1, 2), "outside")

    def test_expert_out_of_range(self):
        bad = np.tile(np.arange(8, dtype=np.uint16), (10, 1))
        bad[0, 0] = 300
        self.fails(record(0, 0, 10, ids=bad) + good()[len(record(0, 0, 10)):], "expert id")

    def test_repeated_expert(self):
        bad = np.tile(np.arange(8, dtype=np.uint16), (10, 1))
        bad[0, 1] = 0
        self.fails(record(0, 0, 10, ids=bad) + good()[len(record(0, 0, 10)):], "distinct")

    def test_nan_weight(self):
        w = np.full((10, 8), 0.125, np.float32)
        w[2, 2] = np.nan
        self.fails(record(0, 0, 10, w=w) + good()[len(record(0, 0, 10)):], "finite")

    def test_weights_not_normalised(self):
        w = np.full((10, 8), 0.13, np.float32)
        self.fails(record(0, 0, 10, w=w) + good()[len(record(0, 0, 10)):], "sum")

    def test_missing_file(self):
        with self.assertRaises(dump.DumpError):
            dump.parse(os.path.join(tempfile.gettempdir(), "no-such-dump-file.bin"), LAYERS, ROUTED)


if __name__ == "__main__":
    unittest.main()
