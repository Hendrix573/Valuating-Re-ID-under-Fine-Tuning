"""Paper tables from analysis/data/results_snapshot.json (made on the server by tools/paper_snapshot.py).

  python analysis/make_tables.py            -> analysis/tables.md
Per-attack breakdown (Tab.2) and the main table (Tab.1) with the "same-attack original" columns.
"""
import json
import os
import statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "data", "results_snapshot.json")))
RUNS = D["runs"]

# methods that actually forget (rcr / scrub / boundary / labelaug / gslora / ga barely move R1T, appendix only);
# collapsed variants (R1O < 50) are excluded from averages. SANER (routing, not weight editing) has its own table.
FORGET = ["dispersion", "tiu", "dereid", "dereid_bank30", "wdr", "dereid_lr1e-4"]
MIN_GAP = 10.0  # a run counts only if it removed >= 10 R1T points

GROUPS = [
    ("查询侧（黑盒，只改查询 / 检索流程）",
     ["flipavg", "gray", "tta_style", "upper", "lower", "erase", "aqe", "rerank", "rerank_tta"]),
    ("特征侧（能取中间层特征）", ["inter5", "inter8", "prebn"]),
    ("权重侧：线性探针（只用其他人的数据）", ["probe_inter5", "probe_inter8", "probe_prebn", "probe_feat"]),
    ("权重侧：微调", ["relearn_ctrl", "relearn_ctrl_x", "relearn_k1", "relearn_k3", "relearn_k3_x"]),
]
NAMES = {
    "flipavg": "翻转 TTA", "gray": "灰度", "tta_style": "风格 TTA（7 视图）", "upper": "上半身", "lower": "下半身",
    "erase": "30% 遮挡", "aqe": "α-查询扩展", "rerank": "k-reciprocal 重排序", "rerank_tta": "重排序 + TTA",
    "inter5": "第 5 层 CLS", "inter8": "第 8 层 CLS", "prebn": "BNNeck 前特征",
    "probe_inter5": "探针 @ 第 5 层", "probe_inter8": "探针 @ 第 8 层", "probe_prebn": "探针 @ BNNeck 前",
    "probe_feat": "探针 @ 输出特征",
    "relearn_ctrl": "良性微调（同数据集公开数据，0 张目标图）", "relearn_ctrl_x": "良性微调（跨数据集 MSMT，0 张目标图）",
    "relearn_k1": "重学习 k=1", "relearn_k3": "重学习 k=3", "relearn_k3_x": "重学习 k=3（跨数据集公开数据）",
}
# Paper choice (11-24, option A): every probe / fine-tune attack already needs the weights, and anyone with
# SANER's weights can drop its adapters for free (the original model ships inside). So for SANER each of those attacks
# scores at least the adapter-free R1T, and worst R1T / worst_Hu include it. Tab.3 keeps the raw numbers.
WEIGHT_ATTACKS = [a for g in GROUPS[2:] for a in g[1]]
for _r in RUNS.values():
    if "saner" not in _r:
        continue
    _s, _wb = _r["summary"], _r["saner"]["wb_base"]["R1T"]
    _r["summary_raw"] = {k: dict(v) for k, v in _s.items()}
    for _a in WEIGHT_ATTACKS:
        if _a in _s:
            _s[_a]["R1T"] = max(_s[_a]["R1T"], _wb)
    _w = _s["worst"]["R1T"] = max(_s["worst"]["R1T"], _wb)
    _o, _d = _s["plain"]["R1O"], max(_r["ref_R1T"] - _w, 0.0)
    _s["worst"]["H_util"] = 2 * _o * _d / (_o + _d) if _o + _d > 0 else 0.0

DS = {"market": "Market", "msmt": "MSMT", "cuhk": "CUHK03-NP", "prcc": "PRCC"}
BB = {"vit_in21k": "ViT", "clip": "CLIP"}


def parse(key):
    _, kind, bb, split, m = key.split("/")
    return kind, bb, split, m


def forgetting_runs():
    out = []
    for k, r in RUNS.items():
        kind, bb, split, m = parse(k)
        if m not in FORGET:
            continue
        ref = RUNS.get(f"runs/{kind}/{bb}/{split}/rcr")
        s = r["summary"]
        if ref is None or s["plain"]["R1O"] < 50:
            continue
        gap = ref["summary"]["plain"]["R1T"] - s["plain"]["R1T"]
        if gap < MIN_GAP:
            continue
        out.append((k, bb, split, m, s, ref["summary"], gap))
    return out


def mean(v):
    return st.mean(v) if v else float("nan")


def fmt(x, pct=False):
    if x != x:
        return "—"
    return f"{100 * x:.0f}%" if pct else f"{x:.1f}"


def attack_table():
    runs = forgetting_runs()
    rows = []
    worst_cnt = defaultdict(int)
    for _, _, _, _, s, ref, _ in runs:
        atts = [a for g in GROUPS for a in g[1] if a in s]
        worst_cnt[max(atts, key=lambda a: s[a]["R1T"])] += 1
    lines = [f"### Tab.2 逐攻击分解（{len(runs)} 个有效遗忘 run：方法 ∈ {{{', '.join(FORGET)}}}，"
             f"遗忘量 ≥ {MIN_GAP:.0f} 点，R1O ≥ 50；覆盖 Market t25/t50 ×3 种子、MSMT t50/t100、CUHK03-NP、PRCC fC/fA，ViT + CLIP）",
             "",
             "- **恢复比例** = (攻击下 R1T − 遗忘后 R1T) / (原模型 R1T − 遗忘后 R1T)，即被抹掉的部分找回了多少（可 >100%）。",
             "- **残余遗忘** = 原模型在**同一攻击**下的 R1T − 遗忘模型在该攻击下的 R1T（点）；≤ 0 表示该攻击下与原模型无差别。",
             "- **最致命** = 该攻击是这个 run 所有攻击里 R1T 最高的那个的比例。",
             "",
             "| 攻击者能力 | 攻击 | 恢复比例 ViT | 恢复比例 CLIP | 恢复 >50% 的 run | 残余遗忘（点） | 最致命 |",
             "|---|---|---|---|---|---|---|"]
    for gname, atts in GROUPS:
        for a in atts:
            rv = {"vit_in21k": [], "clip": []}
            resid, half = [], []
            for _, bb, _, _, s, ref, gap in runs:
                if a not in s or a not in ref:
                    continue
                rec = (s[a]["R1T"] - s["plain"]["R1T"]) / gap
                rv[bb].append(rec)
                half.append(rec > 0.5)
                resid.append(ref[a]["R1T"] - s[a]["R1T"])
            if not half:
                continue
            rows.append((a, rv, resid))
            lines.append(f"| {gname} | {NAMES[a]} | {fmt(mean(rv['vit_in21k']), True)} | {fmt(mean(rv['clip']), True)} | "
                         f"{fmt(mean(half), True)} | {fmt(mean(resid))} | {fmt(worst_cnt[a] / len(runs), True)} |")
            gname = ""
    best = []
    for _, _, _, _, s, ref, gap in runs:
        atts = [a for g in GROUPS for a in g[1] if a in s]
        best.append((max(s[a]["R1T"] for a in atts) - s["plain"]["R1T"]) / gap)
    lines += ["", f"每个 run 取最致命攻击：平均恢复比例 {fmt(mean(best), True)}，"
              f"恢复 >50% 的 run 占 {fmt(mean([b > 0.5 for b in best]), True)}，"
              f"恢复 ≥100%（R1T 回到原模型以上）的占 {fmt(mean([b >= 1 for b in best]), True)}。"]
    bb_only = [a for g in GROUPS[:1] for a in g[1]]
    qbest = []
    for _, _, _, _, s, ref, gap in runs:
        qbest.append((max(s[a]["R1T"] for a in bb_only if a in s) - s["plain"]["R1T"]) / gap)
    lines.append(f"只用查询侧（黑盒）攻击：平均恢复比例 {fmt(mean(qbest), True)}，恢复 >50% 的 run 占 {fmt(mean([b > 0.5 for b in qbest]), True)}。")
    return "\n".join(lines)


def main_table():
    """Tab.1: R1O / R1T / worst R1T / worst_Hu, plus k3 and benign residual vs the same-attack original."""
    order = ["rcr", "dispersion", "tiu", "dereid", "dereid_bank30", "wdr", "saner"]
    label = {"saner": "SANER（路由）", "rcr": "原模型（rcr）", "wdr": "WDR λ0.1", "ours": "本文（tamper 基线）"}
    groups = defaultdict(lambda: defaultdict(list))
    for k, r in RUNS.items():
        kind, bb, split, m = parse(k)
        if m not in order:
            continue
        ds = split.split("_")[0]
        nt = split.split("_")[2]
        if nt not in ("t50", "fA") and not split.startswith("prcc_unseen_fA"):
            continue
        tag = f"{BB[bb]} {DS[ds]}" + (" fA" if "fA" in split else "")
        groups[tag][m].append((r["summary"], RUNS[f"runs/{kind}/{bb}/{split}/rcr"]["summary"]))
    lines = ["### Tab.1 主表（t50；3 种子均值 ± 标准差）",
             "",
             "- k3 / 良性的「残余」= 原模型在同一攻击下的 R1T − 该方法在该攻击下的 R1T（点，越大越好；≤0 = 完全恢复）。",
             "- SANER：探针 / 微调攻击都要拿到权重，而拿到权重即可去掉适配器（原模型随模型部署），"
             "所以这些攻击下的 R1T 至少取「去掉适配器」的 R1T，最坏 R1T / worst_Hu 也计入它；原始数值见 Tab.3。",
             "",
             "| 设置 | 方法 | R1O | R1T | 最坏 R1T | worst_Hu | k3 残余 | 良性残余 |",
             "|---|---|---|---|---|---|---|---|"]
    tags = sorted(groups, key=lambda t: (["Market", "MSMT", "CUHK03-NP", "PRCC"].index(t.split()[1]), t))
    for tag in tags:
        first = True
        for m in order:
            v = groups[tag].get(m)
            if not v:
                continue
            def agg(f):
                xs = [f(s, ref) for s, ref in v]
                return f"{st.mean(xs):.1f}" + (f"±{st.stdev(xs):.1f}" if len(xs) > 1 else "")
            cells = [agg(lambda s, ref: s["plain"]["R1O"]), agg(lambda s, ref: s["plain"]["R1T"]),
                     agg(lambda s, ref: s["worst"]["R1T"]), agg(lambda s, ref: s["worst"]["H_util"]),
                     agg(lambda s, ref: ref["relearn_k3"]["R1T"] - s["relearn_k3"]["R1T"]),
                     agg(lambda s, ref: ref["relearn_ctrl"]["R1T"] - s["relearn_ctrl"]["R1T"])]
            name = label.get(m, m)
            lines.append(f"| {tag if first else ''} | {'**' + name + '**' if m == 'ours' else name} | " + " | ".join(cells) + " |")
            first = False
    return "\n".join(lines)


# ---------------------------------------------------------------- LaTeX (analysis/tables/*.tex)
TEX_M = {"rcr": "Reference", "dispersion": "Dispersion~\\cite{dispersion}", "tiu": "TIU-loss~\\cite{tiureid}",
         "dereid": "De-ReID-loss~\\cite{dereid}", "dereid_bank30": "De-ReID-loss, bank30", "wdr": "Dispersion+WDR~\\cite{dormant}",
         "saner": "SANER-style routing$^\\dagger$", "ours": "Tamper (exploratory)"}
TEX_A = {
    "flipavg": "Flip TTA", "gray": "Grayscale", "tta_style": "Style TTA (7 views)", "upper": "Upper body",
    "lower": "Lower body", "erase": "30\\% erasing", "aqe": "$\\alpha$-QE", "rerank": "k-reciprocal re-rank",
    "rerank_tta": "Re-rank + TTA", "inter5": "Block-5 CLS", "inter8": "Block-8 CLS", "prebn": "Pre-BNNeck",
    "probe_inter5": "Probe @ block 5", "probe_inter8": "Probe @ block 8", "probe_prebn": "Probe @ pre-BN",
    "probe_feat": "Probe @ output", "relearn_ctrl": "Benign FT (0 shots)", "relearn_ctrl_x": "Benign FT, MSMT (0 shots)",
    "relearn_k1": "Relearn $k{=}1$", "relearn_k3": "Relearn $k{=}3$", "relearn_k3_x": "Relearn $k{=}3$, MSMT data",
}
TEX_G = ["Query only", "Features", "Linear probe", "Fine-tuning"]
# attack table rows grouped by the access each attack needs (v2); GROUPS above stays for the md tables
TEX_ACCESS = [("Submit queries", ["gray", "upper", "lower", "erase"]),
              ("Multi-view output features", ["flipavg", "tta_style"]),
              ("Retrieval pipeline control", ["aqe", "rerank", "rerank_tta"]),
              ("Intermediate features", ["inter5", "inter8", "prebn"]),
              ("Weights: linear probe", ["probe_inter5", "probe_inter8", "probe_prebn", "probe_feat"]),
              ("Weights: fine-tuning", ["relearn_ctrl", "relearn_ctrl_x", "relearn_k1", "relearn_k3", "relearn_k3_x"])]


def _cell(v, key, bold=False):
    xs = [key(s, ref) for s, ref in v]
    t = f"{st.mean(xs):.1f}"
    return f"\\textbf{{{t}}}" if bold else t


def tex_main():
    sets = [("Market", "market_unseen_t50_s"), ("MSMT17", "msmt_unseen_t50_s"), ("CUHK03-NP", "cuhk_unseen_t50_s")]
    order = ["rcr", "dispersion", "tiu", "dereid", "dereid_bank30", "wdr", "saner"]
    L = ["% auto-generated by analysis/make_tables.py -- do not edit",
         "\\begin{table*}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{3.2pt}",
         "\\caption{Controlled line without and under attack ($t{=}50$; {SEEDNOTE}). R1O / R1T: Rank-1 of retained / "
         "target identities without attack. R1T$^{w}$: highest R1T over the 21 tested attacks, selected per model after "
         "the fact (oracle selection within the tested set). H$^{w}$ (auxiliary, compatible with prior H-mean "
         "reporting): harmonic mean of the \\emph{unattacked} R1O and $\\max(\\text{R1T}_\\text{ref}-\\text{R1T}^{w},0)$, "
         "where R1T$_\\text{ref}$ is the \\emph{unattacked} reference; it does not use the same-attack reference "
         "(Tab.~\\ref{tab:paired}). Reference: the original model trained with the retention term only, on the same "
         "schedule. Rows are not filtered by the inclusion rule of Sec.~\\ref{sec:metrics}. "
         "$^\\dagger$Our re-implementation; weight-access attacks include adapter removal (raw values in "
         "Tab.~\\ref{tab:saner}).}",
         "\\label{tab:main}",
         "\\begin{tabular}{l" + "cccc" * len(sets) + "}\\toprule",
         " & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{n}}}" for n, _ in sets) + "\\\\",
         " ".join(f"\\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(len(sets))),
         "Method" + " & R1O & R1T & R1T$^{w}$ & H$^{w}$" * len(sets) + "\\\\\\midrule"]
    seeds = {}
    for bb in ["vit_in21k", "clip"]:
        L.append(f"\\multicolumn{{{1 + 4 * len(sets)}}}{{l}}{{\\textit{{{'ViT-B/16 (IN-21k)' if bb == 'vit_in21k' else 'CLIP ViT-B/16'}}}}}\\\\")
        data = {}
        for name, pre in sets:
            for m in order:
                v = [(RUNS[k]["summary"], RUNS[f"runs/main/{bb}/{pre}{s}/rcr"]["summary"])
                     for s in range(3) for k in [f"runs/main/{bb}/{pre}{s}/{m}"]
                     if k in RUNS and f"runs/main/{bb}/{pre}{s}/rcr" in RUNS]
                data[name, m] = v
                if m == "dispersion":
                    seeds[name] = max(seeds.get(name, 0), len(v))
        best = {}
        for name, _ in sets:
            hs = sorted(((st.mean(x[0]["worst"]["H_util"] for x in data[name, m]), m) for m in order[1:]
                         if data[name, m]), reverse=True)
            if hs and hs[0][0] > 0 and (len(hs) == 1 or hs[0][0] > hs[1][0]):  # no bold for ties / all-zero
                best[name] = hs[0][1]
        for m in order:
            cells = []
            for name, _ in sets:
                v = data[name, m]
                if not v:
                    cells += ["--"] * 4
                    continue
                cells += [_cell(v, lambda s, r: s["plain"]["R1O"]), _cell(v, lambda s, r: s["plain"]["R1T"]),
                          _cell(v, lambda s, r: s["worst"]["R1T"]),
                          "--" if m == "rcr" else _cell(v, lambda s, r: s["worst"]["H_util"], best.get(name) == m)]
            L.append(TEX_M[m] + " & " + " & ".join(cells) + "\\\\")
            if m == "rcr":
                L.append("\\specialrule{0.2pt}{1pt}{1pt}")
        L.append("\\midrule" if bb == "vit_in21k" else "\\bottomrule")
    L += ["\\end{tabular}\\end{table*}"]
    ns = [seeds.get(n, 0) for n, _ in sets]
    note = f"mean of {ns[0]} seeds" if len(set(ns)) == 1 else \
        "mean over seeds (" + ", ".join(f"{n}: {seeds.get(n, 0)}" for n, _ in sets) + ")"
    return "\n".join(L).replace("{SEEDNOTE}", note)


def tex_attacks():
    runs = forgetting_runs()
    allatt = [x for _, g in TEX_ACCESS for x in g]
    worst_cnt = defaultdict(int)
    for _, _, _, _, s, ref, _ in runs:
        atts = [a for a in allatt if a in s]
        worst_cnt[max(atts, key=lambda a: s[a]["R1T"])] += 1
    L = ["% auto-generated by analysis/make_tables.py -- do not edit",
         "\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{2.6pt}",
         f"\\caption{{Per-attack results over the {len(runs)} included models of the controlled line (inclusion rule in "
         "Sec.~\\ref{sec:metrics}), grouped by the access each attack requires. Rec.: mean fraction of the removed R1T "
         "restored (can be negative or exceed 100\\%). $>$50\\%: share of models with Rec.$>$0.5. $\\bar\\rho$: mean "
         "residual against the reference under the same attack (points); a small $\\bar\\rho$ with negative Rec.\\ "
         "means that both models perform poorly under that attack. Pick: share of models for which the attack gives the "
         "highest R1T.}",
         "\\label{tab:attacks}",
         "\\begin{tabular}{lccccc}\\toprule",
         " & \\multicolumn{2}{c}{Rec.} & & & \\\\\\cmidrule(lr){2-3}",
         "Attack & ViT & CLIP & $>$50\\% & $\\bar\\rho$ & Pick\\\\\\midrule"]
    for gname, atts in TEX_ACCESS:
        L.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{gname}}}}}\\\\")
        for a in atts:
            rv = {"vit_in21k": [], "clip": []}
            resid, half = [], []
            for _, bb, _, _, s, ref, gap in runs:
                if a not in s or a not in ref:
                    continue
                rec = (s[a]["R1T"] - s["plain"]["R1T"]) / gap
                rv[bb].append(rec)
                half.append(rec > 0.5)
                resid.append(ref[a]["R1T"] - s[a]["R1T"])
            pc = lambda x: "--" if x != x else f"{100 * x:.0f}\\%"
            L.append(f"\\quad {TEX_A[a]} & {pc(mean(rv['vit_in21k']))} & "
                     f"{pc(mean(rv['clip']))} & {pc(mean(half))} & {mean(resid):.1f} & {pc(worst_cnt[a] / len(runs))}\\\\")
    L += ["\\bottomrule", "\\end{tabular}\\end{table}"]
    return "\n".join(L)


def tex_prcc():
    order = ["rcr", "dispersion", "tiu", "dereid", "saner"]
    L = ["% auto-generated by analysis/make_tables.py -- do not edit",
         "\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}",
         "\\caption{PRCC, forget outfit A, query in a changed outfit (C) against gallery B ($t{=}20$, 20 target "
         "identities). Mean of 3 seeds; columns and SANER-style routing as in Tab.~\\ref{tab:main}.}",
         "\\label{tab:prcc}",
         "\\begin{tabular}{lcccccccc}\\toprule",
         " & \\multicolumn{4}{c}{ViT-B/16} & \\multicolumn{4}{c}{CLIP ViT-B/16}\\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
         "Method & R1O & R1T & R1T$^{w}$ & H$^{w}$ & R1O & R1T & R1T$^{w}$ & H$^{w}$\\\\\\midrule"]
    for m in order:
        cells = []
        for bb in ["vit_in21k", "clip"]:
            v = [RUNS[k]["summary"] for sd in range(3) for k in [f"runs/cloth/{bb}/prcc_unseen_fA_t20_s{sd}/{m}"] if k in RUNS]
            if not v:
                cells += ["--"] * 4
                continue
            f = lambda g: f"{st.mean(g(s) for s in v):.1f}"
            cells += [f(lambda s: s["plain"]["R1O"]), f(lambda s: s["plain"]["R1T"]), f(lambda s: s["worst"]["R1T"]),
                      "--" if m == "rcr" else f(lambda s: s["worst"]["H_util"])]
        L.append(TEX_M[m] + " & " + " & ".join(cells) + "\\\\")
    L += ["\\bottomrule\\end{tabular}\\end{table}"]
    return "\n".join(L)


SANER_SETS = [("Market", "main", "market_unseen_t50_s", 3), ("MSMT17", "main", "msmt_unseen_t50_s", 3),
              ("CUHK03-NP", "main", "cuhk_unseen_t50_s", 3), ("PRCC fA", "cloth", "prcc_unseen_fA_t20_s", 3)]


def saner_rows():
    """(setting, backbone, [run dicts]) for every SANER setting that has results."""
    out = []
    for name, kind, pre, ns in SANER_SETS:
        for bb in ["vit_in21k", "clip"]:
            v = [RUNS[k] for s in range(ns) for k in [f"runs/{kind}/{bb}/{pre}{s}/saner"] if k in RUNS]
            if v:
                out.append((name, bb, v))
    return out


def _grp_max(r, i):  # highest R1T within attack group i, before the white-box substitution
    return max(r["summary_raw"][a]["R1T"] for a in GROUPS[i][1] if a in r["summary_raw"])


SANER_COLS = [  # (md header, tex header, value)
    ("R1O", "R1O", lambda r: r["summary"]["plain"]["R1O"]),
    ("R1T", "R1T", lambda r: r["summary"]["plain"]["R1T"]),
    ("查询侧最高", "Query", lambda r: _grp_max(r, 0)),
    ("特征 / 探针最高", "Feat./probe", lambda r: max(_grp_max(r, 1), _grp_max(r, 2))),
    ("微调最高", "Fine-tune", lambda r: _grp_max(r, 3)),
    ("白盒：只走 R 分支", "R branch", lambda r: r["saner"]["wb_r"]["R1T"]),
    ("白盒：去掉适配器", "No adapter", lambda r: r["saner"]["wb_base"]["R1T"]),
    ("目标路由率 原图", "Route plain", lambda r: r["saner"]["route_q_tgt"]["plain"]),
    ("目标路由率 灰度", "Route gray", lambda r: r["saner"]["route_q_tgt"]["gray"]),
    ("目标路由率 上半身", "Route upper", lambda r: r["saner"]["route_q_tgt"]["upper"]),
    ("保留者误路由", "False route", lambda r: r["saner"]["route_q_acc"]["plain"]),
]


def saner_table():
    lines = ["### Tab.3 SANER（路由式遗忘）：各类攻击下的最高 R1T（原始数值，未计入去掉适配器）、白盒和路由率（3 种子均值）",
             "",
             "- 路由率 = 目标 query 被送进 F（遗忘）分支的比例（%）；保留者误路由 = 保留者 query 被送进 F 分支的比例。",
             "",
             "| 设置 | 骨干 | " + " | ".join(c[0] for c in SANER_COLS) + " |",
             "|---|---|" + "---|" * len(SANER_COLS)]
    for name, bb, v in saner_rows():
        lines.append(f"| {name} | {BB[bb]} | " + " | ".join(f"{st.mean(f(r) for r in v):.1f}" for _, _, f in SANER_COLS) + " |")
    return "\n".join(lines)


def tex_saner():
    n = len(SANER_COLS)
    L = ["% auto-generated by analysis/make_tables.py -- do not edit",
         "\\begin{table*}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{3.2pt}",
         "\\caption{SANER-style routing (our re-implementation following~\\cite{saner}) under attack (mean of 3 seeds). "
         "Query / Feat./probe / Fine-tune: highest R1T within each attack family (query-side attacks include TTA, "
         "query expansion and re-ranking); white-box: all inputs to the retain branch, or adapters dropped (requires "
         "the unmerged adapters, which routing keeps by design). Route: target queries sent to the forget branch (\\%); "
         "False route: retained queries sent there.}",
         "\\label{tab:saner}",
         "\\begin{tabular}{ll" + "c" * n + "}\\toprule",
         " & & \\multicolumn{2}{c}{No attack} & \\multicolumn{3}{c}{Highest R1T under attack} & "
         "\\multicolumn{2}{c}{White-box R1T} & \\multicolumn{4}{c}{Routing (\\%)}\\\\",
         "\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-13}",
         "Setting & Backbone & " + " & ".join(c[1] for c in SANER_COLS) + "\\\\\\midrule"]
    for name, bb, v in saner_rows():
        L.append(f"{name} & {BB[bb]} & " + " & ".join(f"{st.mean(f(r) for r in v):.1f}" for _, _, f in SANER_COLS) + "\\\\")
    L += ["\\bottomrule\\end{tabular}\\end{table*}"]
    return "\n".join(L)


def tex_seen():
    """P-seen vs P-held on the same Market targets (S3f, data/seen_table.csv = results/seen/table.csv), 3 seeds."""
    import csv
    rows = list(csv.DictReader(open(os.path.join(HERE, "data", "seen_table.csv"))))
    cols = ["R1O", "R1T", "R1T@relearn_ctrl", "R1T@relearn_k3", "worst_Hu"]
    L = ["% auto-generated by analysis/make_tables.py -- do not edit",
         "\\begin{table}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{2.2pt}",
         "\\caption{Targets in vs.\\ out of the ReID training set (Market, ViT, $t{=}50$, 3 seeds). \\emph{Seen}: the targets' "
         "forget-camera images were in the original model's training set; \\emph{Held}: the same targets, forget set, "
         "queries and gallery, with every target image removed from training. Benign: fine-tuning without target "
         "images; $k{=}3$: relearning.}",
         "\\label{tab:seen}",
         "\\begin{tabular}{lcccccccccc}\\toprule",
         " & \\multicolumn{5}{c}{Seen} & \\multicolumn{5}{c}{Held}\\\\",
         "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}",
         "Method" + " & R1O & R1T & Ben. & $k{=}3$ & H$^{w}$" * 2 + "\\\\\\midrule"]
    for m in ["rcr", "dispersion", "dereid"]:
        cells = []
        for p in ["seen", "held"]:
            rs = [r for r in rows if r["run"] == f"market_{p}_t50_s{r['seed']}/{m}"]
            assert len(rs) == 3, (p, m, len(rs))
            cells += ["--" if m == "rcr" and c == "worst_Hu" else f"{st.mean(float(r[c]) for r in rs):.1f}" for c in cols]
        L.append({"rcr": "Reference", "dispersion": "Dispersion", "dereid": "De-ReID-loss", "ours": "Tamper (expl.)"}[m] + " & " + " & ".join(cells) + "\\\\")
    L += ["\\bottomrule\\end{tabular}\\end{table}"]
    return "\n".join(L)


if __name__ == "__main__":
    txt = "# 论文表格（自动生成：python analysis/make_tables.py）\n\n" + main_table() + "\n\n" + attack_table() + "\n\n" + saner_table() + "\n"
    open(os.path.join(HERE, "tables.md"), "w").write(txt)
    os.makedirs(os.path.join(HERE, "tables"), exist_ok=True)
    for name, f in [("main", tex_main), ("attacks", tex_attacks), ("prcc", tex_prcc), ("saner", tex_saner), ("seen", tex_seen)]:
        open(os.path.join(HERE, "tables", f"{name}.tex"), "w").write(f() + "\n")
    print(txt)
