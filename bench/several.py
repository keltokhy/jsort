"""Does asking for several scales in one run cost any accuracy? Live; about thirty cents.

The 300 excerpts of bench/readability.py are sorted on three descriptions, first in three runs of their own
and then in one run with -e for each. The question is whether the scales that share their pairs, and their
requests, agree with the ones that had a run to themselves, and with the teachers on "easier to read".

    uv run --group bench python bench/readability.py prepare     # once, for the sample
    uv run python bench/several.py                               # uncached, so it can be rerun as a fresh draw
"""

import json
import time

import numpy as np

import jsort

from readability import OUT, spearman

DESCRIPTIONS = ["easier to read", "more emotionally intense", "more technical or scientific"]


def main() -> None:
    data = [json.loads(line) for line in open(OUT / "clear.jsonl")]
    texts, truth = [d["excerpt"] for d in data], np.array([d["easiness"] for d in data])
    pearson = lambda a, b: float(np.corrcoef(a, b)[0, 1])

    def timed(call):
        t0 = time.perf_counter()
        return call(), time.perf_counter() - t0

    alone, again, seconds = [], [], 0.0
    for text in DESCRIPTIONS:
        r, took = timed(lambda: jsort.rank(texts, text, cache=False))
        alone.append(r)
        seconds += took
        again.append(jsort.rank(texts, text, cache=False, seed=1))    # other pairs: how far two runs differ anyway
    together, took = timed(lambda: jsort.rank_all(texts, DESCRIPTIONS, cache=False))
    print(f"three runs: {sum(r.asked for r in alone):,} requests, {seconds:.0f}s; one run: {together[0].asked:,} requests, {took:.0f}s\n")
    print(f"{'description':32s} {'reliability alone':>17} {'together':>9} {'r(alone, together)':>19} {'r(alone, reseeded)':>19}")
    for text, a, b, c in zip(DESCRIPTIONS, alone, together, again):
        print(f"{text:32s} {a.reliability:17.3f} {b.reliability:9.3f} {pearson(a.score, b.score):19.3f} {pearson(a.score, c.score):19.3f}")
    for label, r in (("alone", alone[0]), ("together", together[0])):
        print(f"\nagainst the teachers, {label}: Pearson {pearson(r.score, truth):.3f}, Spearman {spearman(r.score, truth):.3f}", end="")
    print()


if __name__ == "__main__":
    main()
