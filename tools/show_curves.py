"""Print the validation curve of every run (step, R1O, R1T, H, worst R1T) and the best step under an
R1O constraint, so learning rate / number of steps can be chosen from one sweep.

python tools/show_curves.py --runs runs/p0_sweep --min_r1o 75 [--full]
"""
import argparse
import glob
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--min_r1o", type=float, default=75.0, help="only steps with R1O >= this are eligible")
    ap.add_argument("--full", action="store_true", help="print every validation point, not only the summary")
    a = ap.parse_args()
    summary = []
    for p in sorted(glob.glob(os.path.join(a.runs, "**", "log.jsonl"), recursive=True)):
        run = os.path.relpath(os.path.dirname(p), a.runs)
        pts = []
        for line in open(p):
            r = json.loads(line)
            if "plain/acc/R1" not in r or "step" not in r:
                continue
            pts.append((r["step"], r["plain/acc/R1"], r.get("plain/fgt/R1"), r.get("plain/H"), r.get("worst/R1T")))
        if not pts:
            continue
        if a.full:
            print(f"== {run}")
            print("  step    R1O    R1T      H  worstR1T")
            for s, o, t, h, w in pts:
                f = lambda v: "   -  " if v is None else f"{v:6.2f}"  # noqa: E731
                print(f"  {s:4d} {f(o)} {f(t)} {f(h)} {f(w)}")
        ok = [x for x in pts if x[0] > 0 and x[1] >= a.min_r1o and x[3] is not None]
        best = max(ok, key=lambda x: x[3]) if ok else None
        last = pts[-1]
        summary.append((run, best, last))
    print(f"\nbest step per run with R1O >= {a.min_r1o} (by plain H), and the last step:")
    print(f"{'run':40s} {'step':>5s} {'R1O':>6s} {'R1T':>6s} {'H':>6s} {'wR1T':>6s} | "
          f"{'last':>5s} {'R1O':>6s} {'R1T':>6s}")
    for run, b, l in summary:
        bs = "  (none: R1O always below threshold)" if b is None else \
            f"{b[0]:5d} {b[1]:6.2f} {b[2]:6.2f} {b[3]:6.2f} {(b[4] if b[4] is not None else float('nan')):6.2f}"
        print(f"{run:40s} {bs} | {l[0]:5d} {l[1]:6.2f} {(l[2] if l[2] is not None else float('nan')):6.2f}")


if __name__ == "__main__":
    main()
