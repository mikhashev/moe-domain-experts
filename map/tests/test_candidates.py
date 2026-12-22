"""The candidate query on a fake Wikipedia: every filter drops what it should, in order, and the outputs say why.
python -m unittest discover map/tests"""
import json
import os
import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import candidates
import extract

TITLES = {1: "Lens", 2: "A Physicist", 3: "Shared topic", 4: "Short topic", 5: "Old name", 6: "Another physicist",
          7: "Calibration article", 8: "Deleted", 9: "Prism", 10: "Mirror", 12: "List of lenses", 13: "Mirror two", 14: "Never looked at",
          20: "Planet"}
MEMBERS = {"CatA": [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 13, 14], "Lenses": [9], "Optics journals": [11], "CatB": [3, 20]}
SUBCATS = {"CatA": ["Lenses", "Optics journals"], "CatB": []}
QID = {1: "Q1", 2: "Q2", 4: "Q4", 9: "Q9", 10: "Q10", 13: "Q13", 14: "Q14", 20: "Q20"}
HUMANS = {"Q2"}
TEXT = {1: "w " * 10, 4: "w " * 3, 9: "w " * 10, 10: "w " * 10, 13: "w " * 10, 14: "w " * 10, 20: "w " * 10}
CALLS = []


def fake_get(params, api=extract.API):
    CALLS.append(params)
    if api == candidates.WIKIDATA:
        ids = params["ids"].split("|")
        assert len(ids) <= 50
        return {"entities": {q: {"claims": {"P31": [{"mainsnak": {"datavalue": {"value": {"id": "Q5" if q in HUMANS else "Q1"}}}}]}}
                             for q in ids}}
    if params.get("list") == "categorymembers":
        cat = params["cmtitle"].split(":", 1)[1]
        if params["cmnamespace"] == 14:
            return {"query": {"categorymembers": [{"pageid": 1000 + i, "title": f"Category:{c}"} for i, c in enumerate(SUBCATS.get(cat, []))]}}
        return {"query": {"categorymembers": [{"pageid": p, "title": TITLES.get(p, str(p))} for p in MEMBERS[cat]]}}
    ids = [int(x) for x in params["pageids"].split("|")]
    first = "clcontinue" not in params                     # the categories come in two answers
    pages = []
    for p in ids:
        if p == 8:
            pages.append({"pageid": 8, "missing": True})
            continue
        d = {"pageid": p, "title": TITLES[p], "lastrevid": 100 + p}
        if p == 5:
            d["redirect"] = True
        if p in QID:
            d["pageprops"] = {"wikibase_item": QID[p]}
        if p == 6 and not first:
            d["categories"] = [{"title": "Category:1879 births"}]
        elif first:
            d["categories"] = [{"title": "Category:Optics"}]
        pages.append(d)
    out = {"query": {"pages": pages}}
    if first:
        out["continue"] = {"clcontinue": "x", "continue": "||"}
    return out


def fake_fetch(rev):
    p = rev - 100
    return {"page_id": p, "revision_id": rev, "title": TITLES[p], "url": f"u{rev}", "history": f"h{p}", "text": TEXT[p],
            "removed": {"formulas": 1, "formula_chars": 7}}


class Tok:
    def encode(self, text, add_special_tokens):
        assert add_special_tokens is False
        return SimpleNamespace(ids=text.split())


class Query(unittest.TestCase):
    def setUp(self):
        self.saved = (extract.get, extract.fetch, candidates.CATEGORIES, candidates.CALIBRATION, candidates.PER_DOMAIN,
                      candidates.MIN_TOKENS, candidates.time.sleep)
        extract.get, extract.fetch = fake_get, fake_fetch
        candidates.CATEGORIES = {"a": ["CatA"], "b": ["CatB"]}
        candidates.CALIBRATION, candidates.PER_DOMAIN, candidates.MIN_TOKENS = {7}, 4, 5
        candidates.time.sleep = lambda s: None
        self.dir = tempfile.TemporaryDirectory()
        self.out = pathlib.Path(self.dir.name) / "q"
        candidates.run(Tok(), self.out)

    def tearDown(self):
        (extract.get, extract.fetch, candidates.CATEGORIES, candidates.CALIBRATION, candidates.PER_DOMAIN,
         candidates.MIN_TOKENS, candidates.time.sleep) = self.saved
        self.dir.cleanup()

    def lines(self, name):
        return [json.loads(x) for x in (self.out / name).read_text(encoding="utf-8").splitlines()]

    def test_decisions(self):
        got = {(d["domain"], d["page_id"]): d["decision"] for d in self.lines("decisions.jsonl")}
        self.assertEqual(got, {
            ("a", 1): "candidate",
            ("a", 2): "a person (Wikidata instance of human)",
            ("a", 3): "border: found under two domains",
            ("a", 4): "short: 3 tokens",
            ("a", 5): "redirect",
            ("a", 6): "a person (births, deaths or living people category)",
            ("a", 7): "calibration article",
            ("a", 8): "missing",
            ("a", 9): "candidate",
            ("a", 10): "candidate",
            ("a", 12): "list-like title",
            ("a", 13): "candidate",
            ("b", 3): "border: found under two domains",
            ("b", 20): "candidate"})
        orders = [d["order"] for d in self.lines("decisions.jsonl") if d["domain"] == "a"]
        self.assertEqual(orders, list(range(1, 13)))

    def test_candidates(self):
        c = self.lines("candidates.jsonl")
        self.assertEqual([(x["domain"], x["page_id"]) for x in c], [("a", 1), ("a", 9), ("a", 10), ("a", 13), ("b", 20)])
        nine = c[1]
        self.assertEqual(nine["found_through"], "CatA > Lenses")
        self.assertEqual((nine["qid"], nine["revision_id"], nine["history"], nine["n_tokens"], nine["formula_chars"]),
                         ("Q9", 109, "h9", 10, 7))
        self.assertTrue((self.out / "texts" / "9.json").exists())
        self.assertFalse((self.out / "texts" / "4.json").exists())

    def test_pools_and_query(self):
        pools = json.loads((self.out / "pools.json").read_text(encoding="utf-8"))
        self.assertEqual(pools["skipped_subcategories"], {"a": ["Optics journals"], "b": []})
        self.assertNotIn("11", pools["pools"]["a"])
        self.assertEqual(pools["border_by_construction"], [3])
        q = json.loads((self.out / "query.json").read_text(encoding="utf-8"))
        self.assertEqual(q["counts"], {"a": {"pool": 13, "looked_at": 12, "candidates": 4},
                                       "b": {"pool": 2, "looked_at": 2, "candidates": 1}})

    def test_refuses_an_earlier_query(self):
        with self.assertRaises(SystemExit):
            candidates.run(Tok(), self.out)


if __name__ == "__main__":
    unittest.main()
