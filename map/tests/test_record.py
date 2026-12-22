"""Token predicates and the record arithmetic, on the real tokenizer. python -m unittest discover map/tests

Needs the pack tokenizer: set MAP_TOKENIZER to the path of its tokenizer.json (the test is skipped without it).
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import record

TOK = os.environ.get("MAP_TOKENIZER")


@unittest.skipUnless(TOK and os.path.isfile(TOK), "MAP_TOKENIZER not set")
class Predicates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer
        cls.tok = Tokenizer.from_file(TOK)
        cls.no_digit, cls.letter, cls.special = record.token_flags(TOK)

    def one(self, text):
        ids = self.tok.encode(text, add_special_tokens=False).ids
        self.assertEqual(len(ids), 1, f"{text!r} is {len(ids)} tokens: {ids}")
        return ids[0]

    def test_ascii_digit(self):
        i = self.one("7")
        self.assertFalse(self.no_digit[i])
        self.assertFalse(self.letter[i])

    def test_superscript_digit(self):          # str.isdigit() is true for superscripts too: stated in PREREG
        ids = self.tok.encode("²", add_special_tokens=False).ids
        self.assertTrue(any(not self.no_digit[i] for i in ids))

    def test_word(self):
        i = self.one(" the")
        self.assertTrue(self.no_digit[i])
        self.assertTrue(self.letter[i])

    def test_space(self):
        i = self.one(" ")
        self.assertTrue(self.no_digit[i])
        self.assertFalse(self.letter[i])

    def test_underscore(self):
        i = self.one("_")
        self.assertTrue(self.no_digit[i])
        self.assertFalse(self.letter[i])

    def test_non_ascii_letter(self):
        ids = self.tok.encode(" é", add_special_tokens=False).ids
        self.assertTrue(any(self.letter[i] for i in ids))

    def test_special_token(self):
        self.assertTrue(self.special.any())

    def test_no_mixed_tokens_in_this_vocabulary(self):     # digits are always their own tokens here
        self.assertEqual(int((~self.no_digit & self.letter & ~self.special).sum()), 0)

    def test_byte_fragment(self):              # a rare character split into byte pieces: no piece is a letter or a digit
        ids = self.tok.encode("𠜎", add_special_tokens=False).ids
        self.assertGreater(len(ids), 1)
        self.assertFalse(any(self.letter[i] for i in ids))
        self.assertTrue(all(self.no_digit[i] for i in ids))


class Pieces(unittest.TestCase):
    """classify_piece on synthetic pieces in the byte-level alphabet"""
    dec = record.byte_decoder()
    enc = {b: c for c, b in dec.items()}

    def piece(self, b):
        return "".join(self.enc[x] for x in b)

    def test_cases(self):
        cases = {b"A4": (False, True), b" the": (True, True), b"7": (False, False), "²".encode(): (False, False),
                 b"_": (True, False), " é".encode(): (True, True), b" ": (True, False), "𠜎".encode()[:2]: (True, False)}
        for b, want in cases.items():
            self.assertEqual(record.classify_piece(self.piece(b), self.dec), want, b)

    def test_added_token_read_as_is(self):
        self.assertEqual(record.classify_piece("<|im_end|>", self.dec), (True, True))


class Arithmetic(unittest.TestCase):
    def test_counts_and_weights(self):
        layers, routed, vocab = 2, 300, 10
        rng = np.random.default_rng(0)
        ids = np.stack([np.stack([rng.permutation(256)[:8] for _ in range(routed)]) for _ in range(layers)]).astype(np.uint16)
        w = np.full((layers, routed, 8), 0.125, np.float32)
        toks = rng.integers(0, vocab, routed + 1)
        no_digit = np.arange(vocab) % 2 == 0
        letter = np.arange(vocab) % 3 == 0
        special = np.arange(vocab) == 9
        n, hits, weight = record.window_record(toks, ids, w, (no_digit, letter, special), np.array([1, 2, 3]))
        counted = np.zeros(routed, bool)
        counted[256:] = True
        counted &= ~special[toks[:routed]]
        self.assertEqual(n[0], counted.sum())
        self.assertEqual(n[1], (counted & no_digit[toks[:routed]]).sum())
        self.assertEqual(n[3], (counted & np.isin(toks[:routed], [1, 2, 3])).sum())
        self.assertTrue((hits.sum(2) == 8 * n[:, None]).all())
        self.assertEqual(int(weight[0].sum()), int(round(n[0] * 8 * 0.125 / record.UNIT)) * layers)


if __name__ == "__main__":
    unittest.main()
