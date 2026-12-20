import json, glob, os
r = lambda x: None if x is None else round(float(x), 2)
out = {"runs": {}, "grid": {}, "wdiag": {}}
for f in glob.glob("runs/main/*/*/*/final.json") + glob.glob("runs/cloth/*/*/*/final.json"):
    d = json.load(open(f)); a = d["args"]
    out["runs"][os.path.dirname(f)] = {"lr": a.get("lr"), "steps": a.get("steps"), "seed": a.get("seed"), "wdist": a.get("wdist"), "ref_R1T": r(d["ref"]["attacks"]["plain"]["fgt"]["R1"]),
        "summary": {k: {kk: r(vv) for kk, vv in v.items() if isinstance(vv, (int, float))} for k, v in d["summary"].items()}}
    if "saner" in d:  # SANER extras: white-box R1 (R branch only / adapters off), routing rates, tau
        x = d["saner"]
        out["runs"][os.path.dirname(f)]["saner"] = {"tau": r(x["tau"]),
            **{w: {"R1O": r(x[w]["acc"]["R1"]), "R1T": r(x[w]["fgt"]["R1"])} for w in ("wb_r", "wb_base")},
            **{k: {kk: r(vv) for kk, vv in x[k].items()} for k in ("route_q_tgt", "route_q_acc", "route_g_tgt")}}
for f in glob.glob("results/cost_recovery/*.json"):
    d = json.load(open(f))
    out["grid"][os.path.basename(f)[:-5]] = {"plain": [r(d["plain"]["fgt"]["R1"]), r(d["plain"]["acc"]["R1"])],
        **{k: [r(v["fgt"]["R1"]), r(v["acc"]["R1"])] for k, v in d["attacks"].items()}}
for f in glob.glob("results/weight_diag/*.json"):
    out["wdiag"][os.path.basename(f)[:-5]] = json.load(open(f))
print(json.dumps(out, separators=(",", ":")))
