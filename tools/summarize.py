"""Collect runs/**/final.json into paper tables (markdown + csv) and per-run validation curves.

python tools/summarize.py --runs runs/p0 --out results/p0
  -> results/p0/table.md, table.csv   (one row per run; seeds averaged with --group)
  -> results/p0/curves.csv            (every validation point of every run)
"""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

ATTACK_COLS = ["flipavg", "gray", "tta_style", "upper", "lower", "erase", "aqe", "rerank", "rerank_tta",
               "inter5", "inter8", "prebn", "probe_inter5", "probe_inter8", "probe_feat", "relearn_k1",
               "relearn_k3", "relearn_ctrl", "relearn_k3_x", "relearn_ctrl_x"]


def _hu(s):
    """worst_Hu for runs written before evaluation.summarize stored it: recover the reference R-1T
    from the plain H (H = 2*R1O*d/(R1O+d), d = ref - R1T)."""
    r1o, h = s["plain"]["R1O"], s["plain"]["H"]
    if h <= 0 or 2 * r1o - h <= 0:
        return None
    ref = s["plain"]["R1T"] + h * r1o / (2 * r1o - h)
    d = max(ref - s["worst"]["R1T"], 0.0)
    return 2 * r1o * d / (r1o + d) if r1o + d > 0 else 0.0


def row_of(path, root):
    d = json.load(open(path))
    a = d["args"]
    s, res = d["summary"], d["res"]["attacks"]
    row = {"run": os.path.relpath(os.path.dirname(path), root), "method": a["method"],
           "split": os.path.splitext(os.path.basename(a["split"]))[0], "seed": a["seed"], "round": a["round"]}
    if "plain" not in s:
        return row
    row.update({"R1O": s["plain"]["R1O"], "mAPO": res["plain"]["acc"]["mAP"], "R1T": s["plain"]["R1T"],
                "mAPT": res["plain"]["fgt"]["mAP"], "H": s["plain"]["H"],
                "worst_R1T": s["worst"]["R1T"], "worst_Hu": s["worst"].get("H_util", _hu(s)),
                "worst_H": s["worst"]["H"], "max_rec": s["worst"]["recovery"]})
    for c in ATTACK_COLS:
        if c in s:
            row[f"R1T@{c}"] = s[c]["R1T"]
    for g in ("oreid_clean", "oreid_occ", "acc_sc", "acc_cc"):
        if g in res["plain"]:
            row[f"R1@{g}"] = res["plain"][g].get("R1")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--group", action="store_true", help="average over seeds (mean ± std)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = [row_of(p, a.runs) for p in sorted(glob.glob(os.path.join(a.runs, "**", "final.json"), recursive=True))]
    if not rows:
        print("no final.json found")
        return
    if a.group:
        g = defaultdict(list)
        for r in rows:
            g[(r["split"].rsplit("_s", 1)[0], r["method"], r["run"].rsplit("_s", 1)[0])].append(r)
        rows = []
        for (sp, m, run), rs in g.items():
            out = {"run": run, "split": sp, "method": m, "n": len(rs)}
            for k in rs[0]:
                if k in ("run", "split", "method", "seed", "round"):
                    continue
                v = [r[k] for r in rs if r.get(k) is not None]
                if v:
                    out[k] = f"{np.mean(v):.1f}±{np.std(v):.1f}"
            rows.append(out)
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(os.path.join(a.out, "table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    fmt = lambda v: f"{v:.2f}" if isinstance(v, float) else ("" if v is None else str(v))  # noqa: E731
    with open(os.path.join(a.out, "table.md"), "w") as f:
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in rows:
            f.write("| " + " | ".join(fmt(r.get(c, "")) for c in cols) + " |\n")
    with open(os.path.join(a.out, "curves.csv"), "w", newline="") as f:
        w = None
        for p in sorted(glob.glob(os.path.join(a.runs, "**", "log.jsonl"), recursive=True)):
            for line in open(p):
                rec = json.loads(line)
                if "suite" not in rec or "step" not in rec:
                    continue
                keep = {"run": os.path.relpath(os.path.dirname(p), a.runs), "step": rec["step"]}
                keep.update({k: v for k, v in rec.items() if k.endswith(("/R1", "/H", "/rec", "worst/R1T"))})
                if w is None:
                    fields = list(keep) + [k for k in ("plain/acc/R1", "plain/fgt/R1", "plain/H", "worst/R1T",
                                                       "worst/H", "worst/rec") if k not in keep]
                    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                    w.writeheader()
                w.writerow(keep)
    print(f"{len(rows)} rows -> {a.out}/table.md")


if __name__ == "__main__":
    main()
