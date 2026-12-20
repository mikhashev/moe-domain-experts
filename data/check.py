"""Recomputes the ablation table and its tests from ablation_groups.csv. Python 3.9+, no packages.

rise_X: mean rise of the loss, nats, when X is switched off. removed_X: share of the routing weight X held there, before others take its place.
Every group counts the same. Tests: exact sign flip over the domain groups, one-sided.
"""
import csv
import itertools
import pathlib

ROWS = list(csv.DictReader(open(pathlib.Path(__file__).with_name("ablation_groups.csv"), encoding="utf-8")))
RANDOM = [f"random{i}" for i in range(1, 6)]


def mean(x):
    return sum(x) / len(x)


def col(text, name, unseen=False):
    return [float(r[name]) for r in ROWS if r["text"] == text and (not unseen or r["unseen"] == "yes")]


def p_value(d):
    sums = [sum(a * b for a, b in zip(s, d)) for s in itertools.product((1, -1), repeat=len(d))]
    return sum(x >= sum(d) - 1e-12 for x in sums) / len(sums)


def compare(title, x, y):
    d = [a - b for a, b in zip(x, y)]
    print(f"{title}: difference {mean(d):+.4f}, ratio {sum(x) / sum(y):.2f}, p {p_value(d):.4f}, higher in {sum(v > 0 for v in d)} of {len(d)} groups")


def per_weight(arm):
    return [a / b for a, b in zip(col("domain", f"rise_{arm}"), col("domain", f"removed_{arm}"))]


def over_random(f):
    return [mean(v) for v in zip(*(f(a) for a in RANDOM))]


for text, unseen in (("domain", True), ("contrast", True), ("adjacent", False), ("adjacent", True)):
    print(f"{text}{', unseen groups only' if text == 'adjacent' and unseen else ''}: " + ", ".join(
        f"{a} {mean(v):+.4f}" for a, v in (("229", col(text, "rise_229", unseen)), ("random", [mean(col(text, f"rise_{r}", unseen)) for r in RANDOM]),
                                          ("same token", col(text, "rise_same_token", unseen)), ("68", col(text, "rise_68", unseen)))))
compare("229 against random sets, per unit of weight", per_weight("229"), over_random(per_weight))
compare("229 against random sets, raw", col("domain", "rise_229"), over_random(lambda a: col("domain", f"rise_{a}")))
compare("229 against other experts of the same tokens, per unit of weight", per_weight("229"), per_weight("same_token"))
compare("68 against random sets, per unit of weight", per_weight("68"), over_random(per_weight))
compare("68 against other experts of the same tokens, per unit of weight", per_weight("68"), per_weight("same_token_68"))
