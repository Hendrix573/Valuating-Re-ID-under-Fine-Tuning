"""Paper figures from analysis/data/results_snapshot.json -> analysis/figs/*.pdf|png  (needs matplotlib)

  fig1_teaser        R1T after unlearning vs after benign fine-tuning (no target images), Market t50 s0
  fig2_cost_recovery R1T vs fine-tuning steps (cost-recovery curves), Market benign + CUHK03-NP k=3
  fig3_weight_space  linear interpolation original -> unlearned, and L2 distance vs worst-case R1T
  fig1_official      (--official) faithful line: R1T / R1O vs benign fine-tuning steps (analysis/data/traj/*.json)
  fig4_publoss       (--publoss) official De-ReID trajectory + norm-matched random control (stage 39,
                     analysis/data/traj/{market,msmt}.json): R1T vs ||delta||, vs dL_pub, and after benign fine-tuning
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "data", "results_snapshot.json")))
OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)

# reference categorical palette (dataviz skill, light mode), fixed order; neutrals for context lines
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, CTX = "#0b0b0b", "#52514e", "#e4e3df", "#b5b3ad"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 300,
    "lines.linewidth": 2, "pdf.fonttype": 42,
})
LABEL = {"dispersion": "Dispersion", "tiu": "TIU-loss", "dereid": "De-ReID-loss", "dereid_bank30": "De-ReID-loss (bank30)",
         "wdr": "Dispersion+WDR", "ours": "Tamper (exploratory)", "dereid_lr1e-4": "De-ReID-loss lr1e-4",
         "dereid_lr3e-4": "De-ReID-loss lr3e-4*", "original": "reference, same FT", "rcr": "reference, same FT"}


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)


def grid(bb, m, key):
    return D["grid"][f"{bb}_{m}"][key][0]


def fig1():
    ms = ["dispersion", "tiu", "dereid", "dereid_bank30", "wdr", "dereid_lr1e-4", "dereid_lr3e-4"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.85), gridspec_kw={"width_ratios": [len(ms), 6]})
    for ax, bb, key, title in [(axes[0], "vit_in21k", "relearn_ctrl_lr1e-04_s1000", "ViT-B (IN-21k), Market-1501"),
                               (axes[1], "clip", "relearn_ctrl_lr1e-05_s1000", "CLIP ViT-B, Market-1501")]:
        mm = [m for m in ms if f"{bb}_{m}" in D["grid"]]
        x = range(len(mm))
        before = [grid(bb, m, "plain") for m in mm]
        after = [grid(bb, m, key) for m in mm]
        w = 0.38
        ax.bar([i - w / 2 - 0.01 for i in x], before, w, color=C1, label="after unlearning")
        ax.bar([i + w / 2 + 0.01 for i in x], after, w, color=C2, label="+ benign fine-tuning (0 target images)")
        o0, o1 = grid(bb, "original", "plain"), grid(bb, "original", key)
        ax.axhline(o0, color=INK2, lw=1, ls="--")
        ax.axhline(o1, color=INK2, lw=1, ls=":")
        ax.text(len(mm) - 0.5, o0 + 1.5, f"original {o0:.0f}", ha="right", va="bottom", color=INK2, fontsize=7)
        ax.set_xticks(list(x))
        ax.set_xticklabels([LABEL[m] for m in mm], rotation=30, ha="right")
        ax.set_ylim(0, 100)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Target Rank-1 (R1T)")
    h, l = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h += [Line2D([], [], color=INK2, lw=1, ls=":")]
    l += ["original + same fine-tuning"]
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.98))
    save(fig, "fig1_teaser")


def curve(ax, bb, prefix, models, title, context=()):
    steps = ["plain"] + [f"{prefix}_s{s}" for s in (50, 200, 1000)]
    xs = range(len(steps))
    for m in context:
        if f"{bb}_{m}" in D["grid"]:
            ax.plot(xs, [grid(bb, m, k) for k in steps], color=CTX, lw=1, zorder=1)
    for m, c in models:
        ys = [grid(bb, m, k) for k in steps]
        orig = m.endswith("original")
        ax.plot(xs, ys, color=INK2 if orig else c, ls="--" if orig else "-", lw=1.5 if orig else 2,
                marker="o", ms=4, zorder=3, label=LABEL[m.split("_cuhk_")[-1].replace("cuhk_", "")])
    ax.set_xticks(list(xs))
    ax.set_xticklabels(["0", "50", "200", "1000"])
    ax.set_xlabel("fine-tuning steps")
    ax.set_title(title, loc="left")


def fig2():
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.5), sharey=False)
    ctx = ["tiu", "dereid_bank30", "wdr", "dereid_lr1e-4"]
    curve(axes[0], "vit_in21k", "relearn_ctrl_lr1e-04",
          [("original", INK2), ("dispersion", C1), ("dereid", C2)],
          "(a) ViT, Market\nbenign FT, lr 1e-4", ctx)
    curve(axes[1], "clip", "relearn_ctrl_lr1e-05",
          [("original", INK2), ("dispersion", C1), ("dereid", C2)],
          "(b) CLIP, Market\nbenign FT, lr 1e-5", ctx)
    curve(axes[2], "vit_in21k", "relearn_k3_lr1e-04",
          [("cuhk_original", INK2), ("cuhk_dispersion", C1)], "(c) ViT, CUHK03-NP\nk=3, lr 1e-4")
    curve(axes[3], "clip", "relearn_k3_lr1e-05",
          [("cuhk_original", INK2), ("cuhk_dispersion", C1)], "(d) CLIP, CUHK03-NP\nk=3, lr 1e-5")
    for ax in axes[:2]:
        ax.set_ylim(20, 100)
    for ax in axes[2:]:
        ax.set_ylim(20, 100)
    axes[0].set_ylabel("R1T (%)")
    h, l = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h.append(Line2D([], [], color=CTX, lw=1))
    l.append("other baselines")
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.1), fontsize=8)
    fig.tight_layout()
    save(fig, "fig2_cost_recovery")


def fig3():
    wd = D["wdiag"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    ax = axes[0]
    v = wd["vit_in21k_market_t50"]
    al = ["0.25", "0.5", "0.75", "1.0"]
    o = v["rcr"]["interp"]["1.0"]["R1T"]
    for m, c in [("dispersion", C1), ("dereid", C2)]:
        ax.plot([0] + [float(a) for a in al], [o] + [v[m]["interp"][a]["R1T"] for a in al], color=c, marker="o", ms=4,
                label=LABEL[m])
    for m in ["tiu", "dereid_bank30", "wdr", "dereid_lr1e-4", "boundary", "scrub"]:
        if m in v:
            ax.plot([0] + [float(a) for a in al], [o] + [v[m]["interp"][a]["R1T"] for a in al], color=CTX, lw=1, zorder=1)
    ax.set_xlabel(r"interpolation $\alpha$ ($\theta_0 + \alpha(\theta_u-\theta_0)$)")
    ax.set_ylabel("R1T (no attack, %)")
    ax.set_title("(a) ViT, Market: linear path", loc="left")
    ax.legend(loc="lower left", fontsize=8)
    ax = axes[1]
    for bb, c, name in [("vit_in21k", C1, "ViT"), ("clip", C2, "CLIP")]:
        w = wd[f"{bb}_market_t50"]
        pts = []
        for m, rec in w.items():
            r = D["runs"].get(f"runs/main/{bb}/market_unseen_t50_s0/{m}")
            if r is None or m in ("rcr", "wdr_l0.3", "ours") or rec["l2"] < 0.1:
                continue
            pts.append((rec["l2"], r["summary"]["worst"]["R1T"], r["summary"]["plain"]["R1T"], m))
        for l2, wr, pr, m in pts:  # one vertical segment per method: no attack -> worst case
            ax.plot([l2, l2], [pr, wr], color=c, lw=1, alpha=0.6, zorder=2)
        ax.scatter([p[0] for p in pts], [p[2] for p in pts], s=26, facecolor="white", edgecolor=c, lw=1.2, zorder=3,
                   label=f"{name}: no attack")
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=26, color=c, edgecolor="white", lw=1, zorder=4,
                   label=f"{name}: max over tested attacks")
    ax.set_xscale("log")
    ax.set_xlabel(r"$\|\theta_u-\theta_0\|_2$ (log)")
    ax.set_ylabel("R1T (%)")
    ax.set_ylim(0, 100)
    ax.set_title("(b) distance vs. R1T", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), fontsize=7.5, ncol=2, handletextpad=0.2)
    fig.tight_layout()
    save(fig, "fig3_weight_space")


def traj(d):
    """rows (name, ||delta||, dL_pub, R1T, R1T after 50 benign steps) incl. the original; orig + same FT R1T"""
    x = json.load(open(os.path.join(HERE, "data", "traj", f"{d}.json")))
    G, key = x["grid"], "relearn_ctrl_lr1e-05_s50"
    o = G["grid_original.json"]
    rows = [("original", 0.0, 0.0, o["plain"]["fgt"]["R1"], o["attacks"][key]["fgt"]["R1"])]
    for k, v in x["loss"]["models"].items():
        n = os.path.basename(k)[:-3]
        g = G["grid_unlearned.json" if n == "unlearned" else f"traj/grid_{n}.json"]
        rows.append((n, v["dist"], v["dL_pub"], g["plain"]["fgt"]["R1"], g["attacks"][key]["fgt"]["R1"]))
    return rows, o["attacks"][key]["fgt"]["R1"]


def fig_official():
    """Fig. 1: faithful line (official De-ReID code + released models), benign fine-tuning at lr 1e-5"""
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.3), sharey=True)
    steps = [0, 50, 200, 1000]
    for ax, d, name in [(axes[0], "market", "Market-1501"), (axes[1], "msmt", "MSMT17 (V1)")]:
        G = json.load(open(os.path.join(HERE, "data", "traj", f"{d}.json")))["grid"]

        def row(f, met):
            g = G[f]
            return [g["plain"][met]["R1"]] + [g["attacks"][f"relearn_ctrl_lr1e-05_s{s}"][met]["R1"] for s in steps[1:]]
        xs = range(len(steps))
        ax.plot(xs, row("grid_original.json", "fgt"), color=INK2, ls="--", lw=1.5, marker="o", ms=4,
                label="original, same FT: R1T")
        ax.plot(xs, row("grid_unlearned.json", "fgt"), color=C2, marker="o", ms=4, label="unlearned: R1T")
        ax.plot(xs, row("grid_unlearned.json", "acc"), color=C1, lw=1.2, marker="s", ms=3, label="unlearned: R1O")
        ax.set_xticks(list(xs))
        ax.set_xticklabels([str(s) for s in steps])
        ax.set_xlabel("benign FT steps")
        ax.set_title(name, loc="left")
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Rank-1 (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.16), fontsize=7.5, columnspacing=0.8)
    fig.tight_layout()
    save(fig, "fig1_official")


def fig4():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3))
    for d, name, c in [("market", "Market-1501", C1), ("msmt", "MSMT17", C2)]:
        rows, ref = traj(d)
        tr = [r for r in rows if r[0] != "random"]
        rnd = [r for r in rows if r[0] == "random"][0]
        # (a) joins the checkpoints in training order (distance grows monotonically); (b, c) are scatters
        for ax, xi, yi, fmt in [(axes[0], 1, 3, "-o"), (axes[1], 2, 3, "o"), (axes[2], 2, 4, "o")]:
            ax.plot([r[xi] for r in tr], [r[yi] for r in tr], fmt, color=c, ms=3.5, lw=1.2, label=name)
            ax.plot(rnd[xi], rnd[yi], "D", mfc="white", mec=c, mew=1.3, ms=5,
                    label="random, same $\\|\\delta\\|$" if d == "market" else None)
        axes[2].axhline(ref, color=c, lw=1, ls=":")
    axes[0].set_xlabel(r"$\|\theta-\theta_0\|_2$")
    axes[0].set_title("(a) R1T vs. distance", loc="left")
    axes[1].set_xlabel(r"$\Delta\mathcal{L}_\mathrm{pub}$")
    axes[1].set_title("(b) R1T vs. public-loss increase", loc="left")
    axes[2].set_xlabel(r"$\Delta\mathcal{L}_\mathrm{pub}$ before fine-tuning")
    axes[2].set_title("(c) after 50 benign steps", loc="left")
    axes[2].text(0.98, 0.04, "dotted: original + same fine-tuning", transform=axes[2].transAxes, ha="right",
                 fontsize=6.5, color=INK2)
    for ax in axes:
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("R1T (%)")
    axes[0].legend(loc="lower left", fontsize=7.5, handletextpad=0.3)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig4_publoss")


if __name__ == "__main__":
    if "--publoss" in sys.argv:
        fig4()
        sys.exit()
    if "--official" in sys.argv:
        fig_official()
        sys.exit()
    fig1()
    fig2()
    fig3()
    print("saved", sorted(os.listdir(OUT)))
