"""Mean score per benchmark over the result files written by e2e.py.

  python score.py results/run1

Each result file already holds the QA's score (the benchmark's evaluate_single on the voted answer: 1 / 0 for multiple
choice, mean relative accuracy for the numeric OSI-Bench items). QAs that ended with an error are counted and left
out of the mean; they are not scored as 0.
"""
import argparse
import json
from pathlib import Path

from common import BENCHMARKS


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out", help="result directory of e2e.py")
    a = p.parse_args()
    scores, errors = {}, {}
    for path in sorted(Path(a.out).glob("*.json")):
        r = json.loads(path.read_text())
        if r.get("status") == "complete":
            scores.setdefault(r["benchmark"], []).append(float(r["score"]))
        else:
            errors[r["benchmark"]] = errors.get(r["benchmark"], 0) + 1
    names = [b for b in BENCHMARKS if b in scores or b in errors]
    print(f"{'benchmark':<12} {'scored':>6} {'errors':>6} {'score':>6}")
    means = []
    for b in names:
        s = scores.get(b, [])
        mean = 100 * sum(s) / len(s) if s else None
        if mean is not None:
            means.append(mean)
        print(f"{b:<12} {len(s):>6} {errors.get(b, 0):>6} {'-' if mean is None else format(mean, '6.2f'):>6}")
    if means:
        print(f"{'mean':<12} {'':>6} {'':>6} {sum(means) / len(means):6.2f}   (over {len(means)} benchmarks)")


if __name__ == "__main__":
    main()
