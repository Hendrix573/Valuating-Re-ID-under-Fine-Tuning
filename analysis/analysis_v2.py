"""v2 re-aggregation of existing per-model results (no new runs): analysis/data/v2_analysis.md and analysis/tables/paired.tex,
analysis/tables/access.tex (+ tables_zh/ versions).

  1. inclusion: how the 122 models are selected from all weight-editing runs (and what is excluded, why)
  2. recovery distribution for the oracle (strongest of the tested attacks, chosen per model after the fact), the
     fixed attacks and the attack that minimises the same-attack residual: mean, median, mean clipped to [0, 1],
     shares > 50% / >= 100% / < 0
  3. paired table for the fixed fine-tuning attacks on the t50 main settings (3 seeds): R1T before, R1T after,
     retention-only original under the identical attack, residual, R1O after (unlearned and original)
  4. recovery by access, with query-side attacks split by what they actually require
"""
import os
import statistics as st
from collections import defaultdict

from make_tables import DS, BB, GROUPS, RUNS, forgetting_runs, parse

HERE = os.path.dirname(os.path.abspath(__file__))
FIXED = ["relearn_ctrl", "relearn_ctrl_x", "relearn_k1", "relearn_k3", "relearn_k3_x"]
ALL = [a for _, g in GROUPS for a in g]
# access levels by what each attack needs (cumulative)
ACCESS = [
    ("submit queries", ["plain", "gray", "upper", "lower", "erase"]),  # plain: the attacker can always send the query as is
    ("+ output features of several views", ["flipavg", "tta_style"]),
    ("+ control of the retrieval / re-ranking pipeline", ["aqe", "rerank", "rerank_tta"]),
    ("+ intermediate features", ["inter5", "inter8", "prebn"]),
    ("+ weights: linear probe", ["probe_inter5", "probe_inter8", "probe_prebn", "probe_feat"]),
    ("+ weights: fine-tuning", FIXED),
]
ACCESS_TEX = ["Submit queries (grayscale, crops, erasing)", "+ multi-view output features (TTA)",
              "+ retrieval pipeline (QE, re-ranking)", "+ intermediate features", "+ weights: linear probe",
              "+ weights: fine-tuning"]
ACCESS_ZH = ["仅提交查询（灰度、裁剪、遮挡）", "+ 多视图输出特征（TTA）", "+ 控制检索流程（查询扩展、重排序）",
             "+ 中间层特征", "+ 权重：线性探针", "+ 权重：微调"]


def rec(s, a, gap):
    return (s[a]["R1T"] - s["plain"]["R1T"]) / gap


def pct(x):
    return "—" if x != x else f"{100 * x:.0f}%"


def dist(v):
    return dict(mean=st.mean(v), median=st.median(v), clip=st.mean(min(max(x, 0), 1) for x in v),
                half=st.mean(x > 0.5 for x in v), full=st.mean(x >= 1 for x in v), neg=st.mean(x < 0 for x in v),
                n=len(v))


def main():
    L = ["# v2 re-aggregation (existing results only)", ""]
    runs = forgetting_runs()

    # 1. inclusion
    from make_tables import FORGET, MIN_GAP
    cand, low_ro, low_gap, no_ref = [], [], [], []
    for k, r in RUNS.items():
        kind, bb, split, m = parse(k)
        if m not in FORGET:
            continue
        cand.append(k)
        ref = RUNS.get(f"runs/{kind}/{bb}/{split}/rcr")
        if ref is None:
            no_ref.append(k)
            continue
        s = r["summary"]
        if s["plain"]["R1O"] < 50:
            low_ro.append(k)
        elif ref["summary"]["plain"]["R1T"] - s["plain"]["R1T"] < MIN_GAP:
            low_gap.append(k)
    other = defaultdict(int)
    for k in RUNS:
        m = parse(k)[3]
        if m not in FORGET:
            other[m] += 1
    L += ["## 1. Inclusion", "",
          f"- weight-editing runs of the included method variants {FORGET}: {len(cand)}",
          f"- without a retention-only reference run: {len(no_ref)}",
          f"- excluded, R1O < 50 (collapsed): {len(low_ro)} {sorted(low_ro)}",
          f"- excluded, removed < {MIN_GAP:.0f} R1T points: {len(low_gap)} {sorted(low_gap)}",
          f"- included: {len(runs)}",
          f"- other runs in the snapshot (not in the 122): {dict(other)}", ""]
    gaps = sorted(g for *_, g in runs)
    L += [f"- removed R1T (denominator of recovery), points: min {gaps[0]:.1f}, median {st.median(gaps):.1f}, "
          f"max {gaps[-1]:.1f}; models with gap < 20: {sum(g < 20 for g in gaps)}", ""]
    cfg = defaultdict(int)
    for k, bb, split, m, *_ in runs:
        cfg[(split.rsplit('_s', 1)[0], BB[bb])] += 1
    L += ["- settings: " + ", ".join(f"{a} {b}: {n}" for (a, b), n in sorted(cfg.items())), ""]

    # 2. recovery distributions
    L += ["## 2. Recovery distributions over the included models", "",
          "| attack | n | mean | median | mean clipped to [0,1] | >50% | >=100% | <0 |", "|---|---|---|---|---|---|---|---|"]
    rows = {}
    oracle = [max(rec(s, a, gap) for a in ALL if a in s) for *_, s, ref, gap in runs]
    rows["oracle"] = dist(oracle)
    for a in FIXED + ["rerank", "probe_prebn"]:
        rows[a] = dist([rec(s, a, gap) for *_, s, ref, gap in runs if a in s])
    for name, d in rows.items():
        L.append(f"| {name} | {d['n']} | {pct(d['mean'])} | {pct(d['median'])} | {pct(d['clip'])} | {pct(d['half'])} | "
                 f"{pct(d['full'])} | {pct(d['neg'])} |")
    # strata without CUHK (recovery > 100% there)
    nc = [x for x, (k, bb, split, *_) in zip(oracle, runs) if not split.startswith("cuhk")]
    L += ["", f"oracle without CUHK03-NP: n {len(nc)}, mean {pct(st.mean(nc))}, median {pct(st.median(nc))}"]
    for a in ["relearn_ctrl", "relearn_k3"]:
        v = [rec(s, a, gap) for k, bb, split, m, s, ref, gap in runs if a in s and not split.startswith("cuhk")]
        L.append(f"{a} without CUHK03-NP: n {len(v)}, mean {pct(st.mean(v))}, median {pct(st.median(v))}")
    # oracle attack identity and min-residual attack
    best_att = defaultdict(int)
    minres, minres_att, oracle_res = [], defaultdict(int), []
    for *_, s, ref, gap in runs:
        b = max((a for a in ALL if a in s), key=lambda a: s[a]["R1T"])
        best_att[b] += 1
        if b in ref:
            oracle_res.append(ref[b]["R1T"] - s[b]["R1T"])
        rr = [(ref[a]["R1T"] - s[a]["R1T"], a) for a in ALL if a in s and a in ref]
        x, a = min(rr)
        minres.append(x)
        minres_att[a] += 1
    L += ["", f"oracle (max R1T) attack chosen: {dict(sorted(best_att.items(), key=lambda t: -t[1]))}",
          f"residual of the oracle attack: median {st.median(oracle_res):.1f}, mean {st.mean(oracle_res):.1f}",
          f"min-residual attack per model: median residual {st.median(minres):.1f}, mean {st.mean(minres):.1f}, "
          f"share <= 0: {pct(st.mean(x <= 0 for x in minres))}; chosen: "
          f"{dict(sorted(minres_att.items(), key=lambda t: -t[1]))}", ""]

    # 3. paired table, t50 main settings
    L += ["## 3. Paired fixed attacks, t50 main settings (mean of seeds)", "",
          "| setting | method | n | attack | R1T before | R1T after | orig. same attack | residual | R1O after | orig. R1O same attack |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    paired = defaultdict(list)
    for k, bb, split, m, s, ref, gap in runs:
        if "_t50_" not in split or k.split("/")[1] != "main":
            continue
        paired[(split.split("_")[0], bb, m)].append((s, ref))
    tex_rows = []
    order_m = ["dispersion", "tiu", "dereid", "dereid_bank30", "wdr"]
    for ds in ["market", "msmt", "cuhk"]:
        for bb in ["vit_in21k", "clip"]:
            for m in order_m:
                v = paired.get((ds, bb, m))
                if not v:
                    continue
                cells = [len(v)]
                for a in ["relearn_ctrl", "relearn_k3"]:
                    f = lambda g: st.mean(g(s, r) for s, r in v)
                    c = (f(lambda s, r: s["plain"]["R1T"]), f(lambda s, r: s[a]["R1T"]), f(lambda s, r: r[a]["R1T"]),
                         f(lambda s, r: r[a]["R1T"] - s[a]["R1T"]), f(lambda s, r: s[a]["R1O"]),
                         f(lambda s, r: r[a]["R1O"]))
                    L.append(f"| {DS[ds]} {BB[bb]} | {m} | {len(v)} | {a} | " + " | ".join(f"{x:.1f}" for x in c) + " |")
                    cells.append(c)
                tex_rows.append((ds, bb, m, cells))
    write_paired(tex_rows)

    # 4. access
    L += ["", "## 4. Recovery by access (cumulative; best attack available at that level)", "",
          "| access | mean | median | >50% | median residual of that attack |", "|---|---|---|---|---|"]
    avail, acc_rows = [], []
    for (name, atts) in ACCESS:
        avail += atts
        r, res = [], []
        for *_, s, ref, gap in runs:
            aa = [a for a in avail if a in s]
            b = max(aa, key=lambda a: s[a]["R1T"])
            r.append(rec(s, b, gap))
            if b in ref:
                res.append(ref[b]["R1T"] - s[b]["R1T"])
        acc_rows.append((st.mean(r), st.median(r), st.mean(x > 0.5 for x in r), st.median(res)))
        L.append(f"| {name} | {pct(acc_rows[-1][0])} | {pct(acc_rows[-1][1])} | {pct(acc_rows[-1][2])} | "
                 f"{acc_rows[-1][3]:.1f} |")
    write_access(acc_rows, len(runs))

    out = os.path.join(HERE, "data", "v2_analysis.md")
    open(out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


MN = {"dispersion": ("Dispersion", "Dispersion"), "tiu": ("TIU-loss", "TIU 损失"), "dereid": ("De-ReID-loss", "De-ReID 损失"),
      "dereid_bank30": ("De-ReID-loss, bank30", "De-ReID 损失，bank30"), "wdr": ("Dispersion+WDR", "Dispersion+WDR"),
      "ours": ("Tamper (exploratory)", "Tamper（探索性）")}
DSN = {"market": "Market", "msmt": "MSMT17", "cuhk": "CUHK03-NP"}


def write_paired(rows):
    for lang, d in [("en", "tables"), ("zh", "tables_zh")]:
        if lang == "en":
            cap = ("Fixed fine-tuning attacks with a paired reference (controlled line, $t{=}50$, mean over seeds; "
                   "$n$: models after the inclusion rule). For each attack, the reference is the retention-only "
                   "original fine-tuned with the identical data, target images, steps (200), learning rate "
                   "($10^{-5}$), batch and update scope. Before: \\RT\\ of the unlearned model without attack; After: "
                   "\\RT\\ after the attack; Ref.: the reference after the same attack; $\\rho$: Ref.\\ $-$ After; "
                   "\\RO: retained Rank-1 of the attacked unlearned model / of the attacked reference. "
                   "Benign: labeled public identities only, no target image; $k{=}3$: plus three forget-set images "
                   "per target.")
            head = ["Setting", "Method", "$n$", "Before", "After", "Ref.", "$\\rho$", "\\RO", "After", "Ref.",
                    "$\\rho$", "\\RO"]
            grp = ["Benign fine-tuning (0 target images)", "Relearning, $k{=}3$"]
        else:
            cap = ("带配对参照的固定微调攻击（受控线，$t{=}50$，各种子均值；$n$：按纳入规则保留的模型数）。每种攻击的参照是"
                   "仅保留训练的原模型，在完全相同的数据、目标图像、步数（200）、学习率（$10^{-5}$）、batch 和更新范围下"
                   "微调。攻击前：遗忘模型未受攻击时的 \\RT；攻击后：攻击后的 \\RT；参照：参照模型受同样攻击后的 \\RT；"
                   "$\\rho$：参照 $-$ 攻击后；\\RO：攻击后遗忘模型 / 攻击后参照模型的保留 Rank-1。良性：只用有标签的公开"
                   "身份，不含目标图像；$k{=}3$：另加每个目标 3 张遗忘集图像。")
            head = ["设置", "方法", "$n$", "攻击前", "攻击后", "参照", "$\\rho$", "\\RO", "攻击后", "参照", "$\\rho$", "\\RO"]
            grp = ["良性微调（0 张目标图像）", "重学习，$k{=}3$"]
        T = ["% auto-generated by analysis/analysis_v2.py -- do not edit",
             "\\begin{table*}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{3.4pt}",
             f"\\caption{{{cap}}}", "\\label{tab:paired}",
             "\\begin{tabular}{llcccccccccc}\\toprule",
             f" & & & & \\multicolumn{{4}}{{c}}{{{grp[0]}}} & \\multicolumn{{4}}{{c}}{{{grp[1]}}}\\\\",
             "\\cmidrule(lr){5-8}\\cmidrule(lr){9-12}",
             " & ".join(head) + "\\\\\\midrule"]
        prev = None
        for ds, bb, m, cells in rows:
            n, (b0, a0, r0, p0, o0, oo0), (_, a1, r1, p1, o1, oo1) = cells
            tag = f"{DSN[ds]} {BB[bb]}"
            if prev is not None and prev != tag:
                T.append("\\midrule")
            name = MN[m][0 if lang == "en" else 1]
            T.append(f"{tag if tag != prev else ''} & {name} & {n} & {b0:.1f} & {a0:.1f} & {r0:.1f} & {p0:.1f} & "
                     f"{o0:.1f} / {oo0:.1f} & {a1:.1f} & {r1:.1f} & {p1:.1f} & {o1:.1f} / {oo1:.1f}\\\\")
            prev = tag
        T += ["\\bottomrule\\end{tabular}\\end{table*}"]
        open(os.path.join(HERE, d, "paired.tex"), "w").write("\n".join(T) + "\n")


def write_access(rows, n):
    for lang, d, names in [("en", "tables", ACCESS_TEX), ("zh", "tables_zh", ACCESS_ZH)]:
        if lang == "en":
            cap = (f"Recovery by attacker access over the {n} included models (cumulative: each level adds attacks to "
                   "the levels above). For each model the attack with the highest \\RT\\ among those available is "
                   "selected after the fact (oracle selection within the tested set). Mean / median: fraction of the "
                   "removed \\RT\\ restored; $>$50\\%: share of models; $\\rho$: median residual of the selected attack "
                   "against the reference under the same attack (points).")
            head = "Access & Mean & Median & $>$50\\% & $\\rho$"
        else:
            cap = (f"按攻击者权限统计的恢复（{n} 个纳入模型；逐级累加：每一级包含上面各级的攻击）。对每个模型，事后在可用攻击中"
                   "选 \\RT\\ 最高的一个（在所测攻击集合内的 oracle 选择）。均值 / 中位数：被抹掉的 \\RT\\ 中恢复的比例；"
                   "$>$50\\%：模型占比；$\\rho$：所选攻击相对同攻击参照的残余遗忘中位数（点）。")
            head = "权限 & 均值 & 中位数 & $>$50\\% & $\\rho$"
        T = ["% auto-generated by analysis/analysis_v2.py -- do not edit",
             "\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}",
             f"\\caption{{{cap}}}", "\\label{tab:access}", "\\begin{tabular}{lcccc}\\toprule", head + "\\\\\\midrule"]
        for name, (mn, md, h, r) in zip(names, rows):
            T.append(f"{name} & {100 * mn:.0f}\\% & {100 * md:.0f}\\% & {100 * h:.0f}\\% & {r:.1f}\\\\")
        T += ["\\bottomrule\\end{tabular}\\end{table}"]
        open(os.path.join(HERE, d, "access.tex"), "w").write("\n".join(T) + "\n")


if __name__ == "__main__":
    main()
