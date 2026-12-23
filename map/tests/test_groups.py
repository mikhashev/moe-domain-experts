"""groups.py on a small synthetic query: the order of the steps, the representative, the overrules, what is refused and recorded.
python -m unittest discover map/tests"""
import contextlib
import csv
import hashlib
import io
import json
import os
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import groups

A = [{"domain": "A", "page_id": i, "title": f"Topic {i}", "revision_id": 100 + i, "url": f"https://e/{i}"} for i in (1, 2, 3, 4, 5, 6)]
B = [{"domain": "B", "page_id": i, "title": f"Other {i}", "revision_id": 100 + i, "url": f"https://e/{i}"} for i in (11, 12, 13)]
CANDS = A + B
BYID = {c["page_id"]: c for c in CANDS}
HEADER = ["domain", "page_id", "title", "label", "reason", "retells"]


def row(pid, label, retells=""):
    c = BYID[pid]
    return [c["domain"], pid, c["title"], label, "why", retells]


def agreed(label="in"):
    """Both reviewers give every candidate the same label."""
    return {"r1": [row(c["page_id"], label) for c in CANDS], "r2": [row(c["page_id"], label) for c in CANDS]}


def group_of(out, pid):
    return next(g for g in out["groups"] if pid in g["members"])


class Query(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.q = pathlib.Path(self.tmp.name)
        self.write_candidates(CANDS)

    def tearDown(self):
        self.tmp.cleanup()

    def write_candidates(self, cands):
        (self.q / "candidates.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cands), encoding="utf-8", newline="\n")

    def write(self, name, header, rows):
        """writes QUERY_DIR/name; returns the bare name, as groups.py is given it"""
        with open(self.q / name, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        return name

    def path(self, name):
        return str(self.q / name)

    def labels(self, table):
        return [f"{who}={self.write(f'labels_{who}.csv', HEADER, rows)}" for who, rows in table.items()]

    def decisions(self, decided=()):
        """decisions_template.csv as reconcile.py writes it: the reviewers' columns, then decision and note."""
        return ["--decisions", self.path(self.write("decisions_template.csv",
                                                   ["domain", "page_id", "title", "r1", "r2", "decision", "note"],
                                                   [[BYID[p]["domain"], p, BYID[p]["title"], "", "", d, note] for p, d, note in decided]))]

    def run_groups(self, *args):
        with contextlib.redirect_stdout(io.StringIO()):                         # the summary lines are not the tests' output
            code = groups.main([str(self.q), *args, "--out", str(self.q / "groups.json")])
        return code, json.loads((self.q / "groups.json").read_text(encoding="utf-8"))

    def refused(self, table, *args, candidates=None):
        if candidates is not None:
            self.write_candidates(candidates)
        with self.assertRaises(SystemExit):
            self.run_groups(*self.labels(table), *args)

    @staticmethod
    def reps(out, domain):
        return [g["representative"] for g in out["groups"] if g["domain"] == domain]

    def test_agreed_labels_give_one_group_per_article(self):
        code, out = self.run_groups(*self.labels(agreed()), *self.decisions(), "--min", "3")
        self.assertEqual((code, self.reps(out, "A"), self.reps(out, "B")), (0, [1, 2, 3, 4, 5, 6], [11, 12, 13]))
        self.assertEqual(out["counts"], {"A": {"eligible": 6, "groups": 6}, "B": {"eligible": 3, "groups": 3}})
        self.assertEqual([g["id"] for g in out["groups"]], ["A-01", "A-02", "A-03", "A-04", "A-05", "A-06", "B-01", "B-02", "B-03"])
        self.assertEqual(out["groups"][0]["title"], "Topic 1")
        self.assertTrue(all(f == {"label": "in", "by": "agreement", "votes": {"r1": "in", "r2": "in"}, "note": ""}
                            for f in out["final_labels"].values()))
        code, out = self.run_groups(*self.labels(agreed("border")), *self.decisions())
        self.assertEqual((code, out["groups"], [c["status"] for c in out["components"]][:1]), (1, [], ["no eligible article"]))

    def test_component_bridged_by_dropped_articles_keeps_its_group_and_representative(self):
        table = agreed()
        table["r1"][0], table["r2"][0] = row(1, "out", "2 3"), row(1, "out")      # 1 bridges 2 and 3; it is out
        table["r1"][2], table["r2"][2] = row(3, "border"), row(3, "border")
        code, out = self.run_groups(*self.labels(table), *self.decisions())
        self.assertEqual((group_of(out, 2)["members"], group_of(out, 2)["representative"], group_of(out, 2)["bridging"]), ([2], 2, [1, 3]))
        self.assertEqual(self.reps(out, "A"), [2, 4, 5, 6])                      # the smallest page_id, 1, is not eligible
        component = next(c for c in out["components"] if c["members"] == [1, 2, 3])
        self.assertEqual((component["status"], component["representative"], component["group"]), ("group", 2, "A-01"))
        self.assertEqual(component["bridging"], [{"page_id": 1, "label": "out", "excluded": False},
                                                 {"page_id": 3, "label": "border", "excluded": False}])

    def test_a_link_needs_min_reviewers(self):
        table = agreed()
        table["r1"][3] = row(4, "in", "5")                                       # only r1 sees that 4 retells 5
        specs, decided = self.labels(table), self.decisions()
        code, out = self.run_groups(*specs, *decided)
        self.assertEqual((self.reps(out, "A"), out["links"]), ([1, 2, 3, 4, 6], [
            {"a": 4, "b": 5, "proposed_by": ["r1"], "basis": "reviewers", "decision": "join", "reason": ""}]))
        code, out = self.run_groups(*specs, *decided, "--min-reviewers", "2")
        self.assertEqual((self.reps(out, "A"), out["links"][0]["decision"]), ([1, 2, 3, 4, 5, 6], "separate"))

    def test_component_of_two_domains_is_border_whatever_its_labels(self):
        table = agreed()
        table["r1"][0] = row(1, "in", "11")
        code, out = self.run_groups(*self.labels(table), *self.decisions())
        self.assertEqual((self.reps(out, "A"), self.reps(out, "B")), ([2, 3, 4, 5, 6], [12, 13]))
        self.assertEqual(next(c for c in out["components"] if c["members"] == [1, 11])["status"], "border")

    def test_undecided(self):
        table = agreed()
        table["r2"][5] = row(6, "out")                                           # two reviewers, one vote each
        decided = self.decisions()
        self.refused(table, *decided)                                            # the default: nothing is decided by the script
        self.refused(table, *decided, "--undecided", "majority")                 # and one vote against one is no majority
        table["r3"] = [row(c["page_id"], "in") for c in CANDS]
        table["r3"][5] = row(6, "out")
        out = self.run_groups(*self.labels(table), *decided, "--undecided", "majority")[1]
        self.assertEqual((self.reps(out, "A"), out["final_labels"]["6"]), ([1, 2, 3, 4, 5],
                         {"label": "out", "by": "majority", "votes": {"r1": "in", "r2": "out", "r3": "out"}, "note": ""}))
        table["r3"][5] = row(6, "border")
        self.refused(table, *decided, "--undecided", "majority")                 # in, out, border: no majority

    def test_two_of_three_reviewers_is_not_an_agreement(self):
        table = agreed()
        table["r3"] = [row(c["page_id"], "in") for c in CANDS if c["page_id"] != 5]
        self.refused(table, *self.decisions())
        out = self.run_groups(*self.labels(table), *self.decisions(), "--undecided", "majority")[1]
        self.assertEqual((out["final_labels"]["5"]["label"], out["final_labels"]["5"]["by"]), ("in", "majority"))
        table = {"r1": [row(c["page_id"], "in") for c in CANDS if c["page_id"] != 6],
                 "r2": [row(c["page_id"], "in") for c in CANDS if c["page_id"] != 6]}
        self.refused(table, *self.decisions(), "--undecided", "majority")        # labelled by nobody

    def test_decision_wins_and_may_name_an_unanimous_candidate(self):
        table = agreed()
        table["r2"][5] = row(6, "out")
        code, out = self.run_groups(*self.labels(table), *self.decisions([(4, "out", "not the domain"), (6, "border", "the maintainer read it")]))
        self.assertEqual(self.reps(out, "A"), [1, 2, 3, 5])
        self.assertEqual(out["final_labels"]["4"], {"label": "out", "by": "decision", "votes": {"r1": "in", "r2": "in"}, "note": "not the domain"})
        self.assertEqual(out["final_labels"]["6"], {"label": "border", "by": "decision", "votes": {"r1": "in", "r2": "out"}, "note": "the maintainer read it"})

    def test_links_file_overrules_the_reviewers_and_may_join_what_nobody_proposed(self):
        table = agreed()
        table["r1"][3], table["r2"][3] = row(4, "in", "5"), row(4, "in", "5")
        links = self.path(self.write("links.csv", ["a", "b", "decision", "reason"],
                                     [[5, 4, "separate", "one topic, not a retell"], [1, 2, "join", "a sub-article"]]))
        code, out = self.run_groups(*self.labels(table), *self.decisions(), "--links", links)
        self.assertEqual(self.reps(out, "A"), [1, 3, 4, 5, 6])
        by_pair = {(l["a"], l["b"]): l for l in out["links"]}
        self.assertEqual(by_pair[4, 5], {"a": 4, "b": 5, "proposed_by": ["r1", "r2"], "basis": "adjudicated",
                                         "decision": "separate", "reason": "one topic, not a retell"})
        self.assertEqual(by_pair[1, 2], {"a": 1, "b": 2, "proposed_by": [], "basis": "adjudicated",
                                         "decision": "join", "reason": "a sub-article"})
        self.assertEqual((group_of(out, 1)["members"], group_of(out, 1)["representative"]), ([1, 2], 1))
        for bad in ([4, 99, "join", ""], [4, 4, "join", ""], [4, 5, "maybe", ""]):
            name = self.path(self.write("links.csv", ["a", "b", "decision", "reason"], [bad]))
            with self.assertRaises(SystemExit):
                self.run_groups(*self.labels(agreed()), *self.decisions(), "--links", name)

    def test_representative_is_the_smallest_eligible_page_id(self):
        table = agreed()
        table["r1"][1] = row(2, "in", "5 6")                                     # one component: 2, 5, 6
        specs, decided = self.labels(table), self.decisions()
        self.assertEqual([(g["members"], g["representative"]) for g in self.run_groups(*specs, *decided)[1]["groups"] if 2 in g["members"]],
                         [([2, 5, 6], 2)])
        out = self.run_groups(*specs, *decided, "--exclude", "2")[1]
        g = group_of(out, 5)
        self.assertEqual((g["members"], g["representative"], g["bridging"]), ([5, 6], 5, [2]))
        component = next(c for c in out["components"] if c["representative"] == 5)
        self.assertEqual((component["members"], component["bridging"]), ([2, 5, 6], [{"page_id": 2, "label": "in", "excluded": True}]))
        out = self.run_groups(*specs, *decided, "--exclude", "5,2")[1]
        self.assertEqual((group_of(out, 6)["members"], group_of(out, 6)["representative"]), ([6], 6))
        self.assertEqual(next(c for c in out["components"] if c["members"] == [2, 5, 6])["status"], "group")
        self.refused(agreed(), *decided, "--exclude", "99")

    def test_domain_under_min_is_named_and_exits_1(self):
        code, out = self.run_groups(*self.labels(agreed()), *self.decisions(), "--min", "5")
        self.assertEqual((code, out["under_min"], out["rule"]["min_groups"]), (1, ["B"], 5))

    def test_refused_inputs(self):
        table = agreed()
        table["r1"][0] = row(1, "IN")
        self.refused(table, *self.decisions())                                   # a label outside in, out, border
        self.refused(agreed(), *self.decisions(), candidates=CANDS + [CANDS[0]])  # a candidate twice
        with self.assertRaises(SystemExit):
            self.run_groups("r1=labels_r1.csv", "r1=labels_r1.csv", *self.decisions())
        table = agreed()
        table["r1"][0] = row(1, "in", "99")
        self.refused(table, *self.decisions())                                   # retells what is not a candidate
        table = agreed()
        table["r1"].append(row(3, ""))
        self.refused(table, *self.decisions())                                   # a reviewer gives a candidate twice, once empty
        for wrong in ([["B", 1, "Topic 1", "in", "", ""], [["A", 1, "Different", "in", "", ""]]]):
            table = agreed()
            table["r1"][0] = wrong
            self.refused(table, *self.decisions())                               # another domain, another title
        for decided in ([(1, "maybe", "")], [(1, "out", ""), (1, "in", "")]):
            self.refused(agreed(), *self.decisions(decided))                         # not a label; decided twice
        for rows in ([["A", 99, "out"]], [["B", 1, "out"]]):                           # not a candidate; another domain
            self.refused(agreed(), "--decisions", self.path(self.write("decisions_template.csv", ["domain", "page_id", "decision"], rows)))

    def test_records_every_file_link_and_rule(self):
        table = agreed()
        table["r1"][1] = row(2, "in", "3")
        specs = self.labels(table)
        out = self.run_groups(*specs, *self.decisions(), "--min-reviewers", "2", "--undecided", "majority")[1]
        hashes = {(f["role"], f["name"]): f["sha256"] for f in out["files"]}
        for role, name in (("candidates", "candidates.jsonl"), ("labels", "labels_r1.csv"), ("labels", "labels_r2.csv"),
                           ("decisions", str(self.q / "decisions_template.csv"))):
            self.assertEqual(hashes[role, name], hashlib.sha256(pathlib.Path(self.q / name if role != "decisions" else name)
                                                                 .read_bytes()).hexdigest())
        self.assertEqual(out["rule"], {"version": groups.RULE_VERSION, "min_reviewers_per_link": 2, "undecided": "majority",
                                       "min_groups": 44, "split": [12, 16, 16], "excluded": []})
        self.assertEqual((out["reviewers"], out["candidates"], out["links"]), (["r1", "r2"], len(CANDS), [
            {"a": 2, "b": 3, "proposed_by": ["r1"], "basis": "reviewers", "decision": "separate", "reason": ""}]))


if __name__ == "__main__":
    unittest.main()
