"""Per-target analysis: does forgettability / recoverability depend on neighbourhood hardness?

Reads final.json files (full suite) and writes one row per (run, target):
  hardness (original model), AP before, AP after, AP after each attack.
Prints the Spearman correlation between hardness and AP-after / worst-attack AP per run.
"""
import argparse
import csv
import glob
import json
import os

import numpy as np


def spearman(x, y):
    if len(x) < 3:
        return float("nan")
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for root in a.runs:
        for p in sorted(glob.glob(os.path.join(root, "**", "final.json"), recursive=True)):
            d = json.load(open(p))
            hard = d["ref"].get("hardness", {})
            before = d["ref"].get("per_target", {}).get("plain", {})
            after = d["res"].get("per_target", {})
            if not hard or "plain" not in after:
                continue
            run = os.path.join(os.path.basename(os.path.normpath(root)), os.path.relpath(os.path.dirname(p), root))
            xs, ys, ws = [], [], []
            for pid, h in hard.items():
                row = {"run": run, "method": d["args"]["method"], "pid": pid, "hardness": h,
                       "AP_before": before.get(pid), "AP_after": after["plain"].get(pid)}
                atk = {k: v.get(pid) for k, v in after.items() if k != "plain" and v.get(pid) is not None}
                row.update({f"AP@{k}": v for k, v in atk.items()})
                row["AP_worst_attack"] = max(atk.values()) if atk else None
                rows.append(row)
                if row["AP_after"] is not None:
                    xs.append(h), ys.append(row["AP_after"]), ws.append(row["AP_worst_attack"] or row["AP_after"])
            print(f"{run}: n={len(xs)} spearman(hardness, AP_after)={spearman(xs, ys):.3f} "
                  f"spearman(hardness, AP_worst_attack)={spearman(xs, ws):.3f}")
    if not rows:
        print("no full-suite final.json with per-target results found")
        return
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
