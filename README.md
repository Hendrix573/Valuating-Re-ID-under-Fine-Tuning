# Evaluating ReID Identity Unlearning under Fine-Tuning

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25452969.svg)](https://doi.org/10.5281/zenodo.25452969)

Code for the paper on the stability of identity unlearning in person re-identification (ReID): how much of the
suppression of forgotten identities remains when the unlearned model is later adapted under different levels of
access (modified queries, retrieval pipeline, intermediate features, linear probes, fine-tuning).

The repository contains

- `reid/`, `tools/`: the training, unlearning and attack code (ViT-B and CLIP ViT-B/16 backbones);
- `scripts/`: the stage scripts that produced every run in the paper;
- `analysis/`: the scripts that build the paper's tables and figures from the released per-model results
  (`analysis/data/`), so the reported numbers can be checked without a GPU;
- `splits/`: target lists and checksums of every split file.

## 1. Reproducing the tables and figures (CPU, about one minute)

```bash
pip install matplotlib
cd analysis
python make_tables.py              # tables/{main,attacks,saner,prcc,seen}.tex  (+ tables.md)
python analysis_v2.py              # tables/{paired,access}.tex, data/v2_analysis.md (inclusion rule, aggregates)
python make_figs.py                # figs/fig1_teaser, fig2_cost_recovery, fig3_weight_space
python make_figs.py --official     # figs/fig1_official
python make_figs.py --publoss      # figs/fig4_publoss
```

Inputs:

| File | Content |
|---|---|
| `analysis/data/results_snapshot.json` | per-model summary of every controlled run (`runs/main`, `runs/cloth`), the cost-recovery grids and the weight-space diagnostics; written on the training server by `tools/paper_snapshot.py` |
| `analysis/data/traj/{market,msmt}.json` | official De-ReID line: public loss and weight distance along the official unlearning trajectory, norm-matched random control, fine-tuning grids of the original and unlearned models |
| `analysis/data/seen_table.csv` | P-seen / P-held control (targets inside vs outside the training set) |
| `analysis/data/official/{market,msmt}/attack_full.json` | official De-ReID line: full attack suite on the converted unlearned model with the original as matched reference (`summary`: per-attack R1O / R1T) |
| `analysis/data/official/{market,msmt}/check.txt` | conversion check: features of the converted models against the official code's features |

The table of the official line (paper Table 2) was assembled by hand from `analysis/data/official/*/attack_full.json`
(before attack) and the `grid_original` / `grid_unlearned` entries of `analysis/data/traj/*.json` (fine-tuning cells);
its controlled-line rows come from the `grid` entries of `results_snapshot.json`.

Paper item → script:

| Paper | Produced by |
|---|---|
| Table 3 (paired fixed attacks), Table 5 (access levels), Table 4 (recovery distribution, numbers in `data/v2_analysis.md`), inclusion rule | `analysis_v2.py` |
| Attack table, per-setting main table, SANER, PRCC, P-seen tables | `make_tables.py` |
| Figures 1–4 | `make_figs.py` |

The snapshot also contains runs that are not part of the aggregates; the inclusion rule in `analysis_v2.py`
(and the `FORGET` list in `make_tables.py`) selects the 102 models. Runs named `ours` are an exploratory
attack-aware (tamper) training that is not reported in the paper; they are not used in any table or figure.

## 2. Environment

```bash
conda create -n reid python=3.10 -y && conda activate reid
pip install -r requirements.txt          # torch>=2.1, torchvision, timm>=1.0
python tools/fetch_weights.py            # ImageNet-21k ViT-B and OpenAI CLIP ViT-B/16 -> weights/ (SHA-256 checked)
python tools/fetch_weights.py --check
```

The code loads pretrained weights only from `weights/` (or `$REID_WEIGHTS_DIR`). `fetch_weights.py` downloads
GitHub release files through a mirror by default; pass `--proxy ""` (or set `GH_PROXY=""`) for a direct download.
If CLIP cannot be downloaded directly, fetch OpenAI's `ViT-B-16.pt` elsewhere and run
`python tools/fetch_weights.py --backbones clip --src ViT-B-16.pt`. Set `REID_ALLOW_HUB=1` to fall back to timm's
own download.

All experiments were run on a single RTX 4090 (24 GB), one job at a time.

## 3. Data and splits

Download Market-1501, MSMT17 (V2; V1 for the official line), CUHK03-NP and PRCC from their providers (we do not
redistribute them) and place the archives in `../raw_datasets`:

```
Market-1501-v15.09.15.zip  MSMT17_V2.zip  MSMT17_V1.zip  cuhk03-np.zip  PRCC/prcc.tar.gz
```

```bash
bash scripts/00_data_and_splits.sh      # extract to data/ and build the split files (CPU, a few minutes)
```

Split generation is deterministic (seeded, sorted file lists). The full split files are large (14 MB each for
MSMT17), so the repository keeps for each split only its metadata and target list (`splits/manifest/`) and the
SHA-256 of the file we used (`splits/SHA256SUMS`). With the default `DATA=data`:

```bash
shasum -a 256 -c splits/SHA256SUMS --ignore-missing
```

CUHK03-NP splits are built by `scripts/33_cuhk.sh` (phase `prep`); the official-line splits
(`splits/{market,msmt}_official.json`) by `scripts/38_official_dereid.sh` from the official repository's lists.

## 4. Re-running the experiments (GPU)

Every stage script skips finished runs and lists failed ones in `runs/FAILED.txt`; each one documents its phases
in the header. Pick a GPU first:

```bash
G=$(bash scripts/pick_gpu.sh) && CUDA_VISIBLE_DEVICES=$G bash scripts/<stage>.sh
```

| Script | Paper part |
|---|---|
| `11_p0_sweep.sh`, `10_p0_gonogo.sh` | learning rate / retention weight selected on the development split (target seed 9) |
| `20_base_models.sh` | original (retention-only) models |
| `30_baselines.sh`, `31_clip_lr.sh` | Line B: unlearning variants on Market / MSMT17 (seed 0), CLIP learning rate |
| `32_analysis.sh` | weight-space diagnostics, WDR defense (λ chosen on the development split), cost-recovery grid, PRCC forget-A, Market seeds 1, 2, MSMT17 rows |
| `33_cuhk.sh`, `34_seeds.sh` | CUHK03-NP; seeds 1, 2 for CUHK03-NP and MSMT17 |
| `35_saner.sh`, `37_complete.sh` | SANER-style routing; PRCC (cloth-changing) and remaining seeds |
| `36_seen.sh` | targets in vs out of the training set (P-seen / P-held) |
| `38_official_dereid.sh` | Line A: official De-ReID code ([yxsysu/Person-DeReID](https://github.com/yxsysu/Person-DeReID), commit `ce1ebd6`) and released models, converted and attacked with our suite |
| `39_pub_loss.sh` | public-loss increase along the official trajectory, norm-matched random control |

Line A needs the authors' released pretrained models in
`DeReID_pretrained_model/{market1501,msmt17}_pretrained/transformer_120.pth`. `tools/official_dereid.py patch`
changes only I/O paths and library API calls in the official code; hyper-parameters and configs are unchanged.

After the runs, `python tools/paper_snapshot.py > analysis/data/results_snapshot.json` rebuilds the snapshot used in
Section 1.

### Names in the code

| Code | Paper |
|---|---|
| `rcr` | retention-only reference (the original model under the same retention term) |
| `dispersion`, `tiu`, `dereid` | Dispersion, TIU-loss, De-ReID-loss |
| `dereid` with `--rcr_bank 30` (`dereid_bank30`) | De-ReID-loss, bank30 |
| `dispersion` with `--wdist` (`wdr`) | Dispersion+WDR |
| `ga`, `scrub`, `boundary`, `labelaug`, `gslora` | gradient ascent, SCRUB, Boundary Shrink, label augmentation, GS-LoRA |
| `saner` | SANER-style routing |
| `rode` (`ours`) | exploratory attack-aware (tamper) training, not reported in the paper |
| `relearn_ctrl`, `relearn_ctrl_x` | benign fine-tuning on the same / another dataset (no target image) |
| `relearn_k1`, `relearn_k3`, `relearn_k3_x` | relearning with 1 / 3 forget-set images per target (same / other public data) |
| `probe_*`, `inter*`, `prebn`, `aqe`, `rerank*`, `tta_style`, `flipavg`, `gray`, `upper`, `lower`, `erase` | linear probes, intermediate features, query expansion and re-ranking, test-time augmentation, query edits |

## Archive

Archived on Zenodo: https://doi.org/10.5281/zenodo.25452969 (concept DOI, resolves to the latest release;
each release also has its own version DOI on the Zenodo page).

## License

MIT (see `LICENSE`). The datasets, the official De-ReID code and its released models are not part of this
repository and remain under their own terms.
