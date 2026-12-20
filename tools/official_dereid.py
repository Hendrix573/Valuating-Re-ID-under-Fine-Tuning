"""Faithful De-ReID line (P0-1): run the official code (github.com/yxsysu/Person-DeReID) and hand its models to our
attack suite.

  patch    make the official checkout runnable here (dataset roots from env, numpy/torch API fixes, no `visualizer`).
           Only I/O and API compatibility changes; losses, schedule and hyper-parameters are untouched.
  split    rebuild the official protocol as one of our split JSONs: pretrain = first 600 (Market) / 900 (MSMT) train
           ids, retain = the remaining train ids (unlabelled), forget = data/<ds>/target_person.txt, query/gallery =
           new_query/new_gallery (forget images are already removed from them), targets = the first TGT_DATA.PID ids.
  convert  official checkpoint(s) -> our ReIDNet checkpoint: the pretrained model (`--base`), optionally with an
           official LoRA checkpoint merged in (`--lora`). Retrieval uses the pre-BN feature as in the official test.
  check    feature equality between the official model (their code, loralib merge on eval) and our converted one.

python tools/official_dereid.py split --repo ext/Person-DeReID --dataset market1501 --out splits/market_official.json
python tools/official_dereid.py convert --base DeReID_pretrained_model/market1501_pretrained/transformer_120.pth \
    --lora runs/official/market/transformer_300.pth --out runs/official/market/unlearned.pt
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEST_PID_OFFSET, DISTRACTOR_PID = 100000, -100  # = reid.data (not imported: `split` must run without torch)

N_PRETRAIN = {"market1501": 600, "msmt17": 900}  # `bar` in the official dataset classes
N_TARGETS = {"market1501": 50, "msmt17": 100}   # TGT_DATA.PID in configs/DeReIDMarket/exp_32.yml, DeReIDMSMT/exp_2.yml
OFFICIAL_COMMIT = "ce1ebd685f85c99d37bc37ed13ce8f59ac590ed8"


# ---------------------------------------------------------------------------------------------------- patch
def patch(a):
    def edit(rel, subs):
        p = os.path.join(a.repo, rel)
        s = open(p).read()
        for old, new in subs:
            if new in s:
                continue
            assert old in s, f"{rel}: pattern not found: {old!r}"
            s = s.replace(old, new, 1)
        open(p, "w").write(s)
        print("patched", rel)

    edit("datasets/market1501.py", [("DATASET_ROOT = '/mnt/Datasets/reid_dataset/market1501'",
                                     "DATASET_ROOT = os.environ['DEREID_MARKET_ROOT']"),
                                    ("import os.path as osp", "import os\nimport os.path as osp")])
    edit("datasets/msmt17.py", [("DATASET_ROOT = '/data/yixing/msmt17_v1'",
                                 "DATASET_ROOT = os.environ['DEREID_MSMT_ROOT']"),
                                ("import os.path as osp", "import os\nimport os.path as osp")])
    edit("datasets/randaugment.py", [("astype(np.int)", "astype(int)")])  # np.int was removed in numpy 1.24
    edit("processor/finetune_processor.py", [
        ("ema_param.data.mul_(alpha).add_(1 - alpha, param.data)",  # removed torch overload, same arithmetic
         "ema_param.data.mul_(alpha).add_(param.data, alpha=1 - alpha)"),
        ("reduction='elementwise_mean')\n        return loss", "reduction='mean')\n        return loss")])
    edit("model/backbones/LoRAformer.py", [("from visualizer import get_local",  # attention-map debugging only
                                            "get_local = lambda name: (lambda f: f)")])


# ---------------------------------------------------------------------------------------------------- split
def _read_list(path):
    with open(path) as f:
        return [(ln.split()[0], int(ln.split()[1])) for ln in f if ln.strip()]


def split(a):
    ds, lists = a.dataset, os.path.join(a.repo, "data", a.dataset)
    if ds == "market1501":
        pat = re.compile(r"([-\d]+)_c(\d)")
        cam_of = lambda rel: int(pat.search(os.path.basename(rel)).group(2)) - 1  # noqa: E731
        test_path = lambda rel: os.path.join("market1501", rel)  # noqa: E731  rel = query/... | bounding_box_test/...
        tr_dir = os.path.join(a.data_root, "market1501", "bounding_box_train")
        train = []
        for f in sorted(os.listdir(tr_dir)):
            m = pat.search(f)
            if f.endswith(".jpg") and m and int(m.group(1)) != -1:
                train.append((os.path.join("market1501", "bounding_box_train", f), int(m.group(1))))
        ids = sorted({p for _, p in train})
        label = {p: i for i, p in enumerate(ids)}  # official relabel=True, then `label < bar`
    else:  # MSMT17: the official code uses V1 (data/msmt17_v1/{train,test,list_*.txt}); fall back to V2 (face-masked,
        # same file names and lists) only when V1 is not unpacked
        v1 = os.path.isdir(os.path.join(a.data_root, "msmt17_v1", "train"))
        base, tr, te = ("msmt17_v1", "train", "test") if v1 else ("msmt17", "mask_train_v2", "mask_test_v2")
        print("MSMT17 version:", "V1" if v1 else "V2 (deviation from the official setup)")
        cam_of = lambda rel: int(os.path.basename(rel).split("_")[2]) - 1  # noqa: E731
        test_path = lambda rel: os.path.join(base, te, rel)  # noqa: E731
        train = [(os.path.join(base, tr, r), p)
                 for lst in ("list_train.txt", "list_val.txt")  # official: train += val
                 for r, p in _read_list(os.path.join(a.data_root, base, lst))]
        label = {p: p for _, p in train}  # MSMT list labels are already 0..1040
    bar = N_PRETRAIN[ds]
    item = lambda path, pid: dict(path=path, pid=pid, cam=cam_of(path))  # noqa: E731
    pretrain = [item(p, pid) for p, pid in train if label[pid] < bar]
    retain = [item(p, pid) for p, pid in train if label[pid] >= bar]

    tp = _read_list(os.path.join(lists, "target_person.txt"))
    all_t = sorted({p for _, p in tp})
    tgt = set(all_t[:N_TARGETS[ds]])
    assert tgt == set(all_t), "targets must be all listed target persons (else 'other' queries are ambiguous)"
    T = lambda pid: pid + TEST_PID_OFFSET  # noqa: E731
    forget = [dict(item(test_path(r), T(p)), round=0, group="tgt") for r, p in tp if p in tgt]
    query = [dict(item(test_path(r), T(p)), group="tgt" if p in tgt else "acc")
             for r, p in _read_list(os.path.join(lists, "new_query.txt")) if p != -1]
    gallery = [item(test_path(r), DISTRACTOR_PID if (p == 0 and ds == "market1501") else T(p))
               for r, p in _read_list(os.path.join(lists, "new_gallery.txt")) if p != -1]

    missing = [it["path"] for it in pretrain + retain + forget + query + gallery
               if not os.path.exists(os.path.join(a.data_root, it["path"]))]
    if missing:
        sys.exit(f"{len(missing)} images missing under {a.data_root}, e.g. {missing[:3]}")
    cnt = lambda items, pid: sum(it["pid"] == pid for it in items)  # noqa: E731
    targets = [dict(pid=T(p), round=0, n_forget=cnt(forget, T(p)), n_query=cnt(query, T(p)),
                    n_gallery=cnt(gallery, T(p))) for p in sorted(tgt)]
    out = dict(meta=dict(dataset=ds, data_root=a.data_root, protocol="official_dereid", source=OFFICIAL_COMMIT,
                         n_pretrain_ids=bar, n_pretrain=len(pretrain), n_retain_unlabeled=len(retain),
                         n_forget=len(forget), n_query=len(query), n_gallery=len(gallery), n_targets=len(targets),
                         n_tgt_query=sum(q["group"] == "tgt" for q in query),
                         n_tgt_gallery=sum(t["n_gallery"] for t in targets)),
               pretrain=pretrain, retain_unlabeled=retain, forget=forget, query=query, gallery=gallery,
               targets=targets)
    with open(a.out, "w") as f:
        json.dump(out, f)
    print(out["meta"])


# ---------------------------------------------------------------------------------------------------- convert
def _lora_delta(sd, prefix, alpha, groups=None, out_dim=None):
    """Merged update of a loralib layer. lora.Linear is plain B @ A. MergedLinear (fused qkv) stacks the enabled
    groups (e.g. q and v) in lora_A (r rows each) / lora_B (one output block each) and writes each product into the
    output rows of its group (loralib's grouped conv1d + zero_pad). Scaling = alpha / r."""
    import torch
    A, B = sd[prefix + ".lora_A"].float(), sd[prefix + ".lora_B"].float()
    if groups is None:
        return B @ A * (alpha / A.shape[0])
    r, n = A.shape[0] // len(groups), B.shape[0] // len(groups)
    delta = torch.zeros(out_dim, A.shape[1])
    for i, rows in enumerate(groups):
        assert len(rows) == n
        delta[rows] = B[i * n:(i + 1) * n] @ A[i * r:(i + 1) * r] * (alpha / r)
    return delta


def to_reidnet(base_path, lora_path=None, alpha=32.0, qkv_groups="qv"):
    import torch
    from reid.model import ReIDNet
    m = ReIDNet("vit_in21k", 0, (256, 128), pretrained=False)
    m.cfg["feat_pre_bn"] = True
    sd = torch.load(base_path, map_location="cpu")
    if lora_path:  # bias='lora_only' checkpoints also carry the (untrained) biases of the LoRA layers
        lsd = torch.load(lora_path, map_location="cpu")
        sd.update({k: v for k, v in lsd.items() if "lora_" not in k})
    new = {}
    for k, v in sd.items():
        k = k.replace("module.", "")
        if k.startswith("classifier") or k.startswith("base.fc"):
            continue
        new[k.replace("base.", "vit.", 1) if k.startswith("base.") else k.replace("bottleneck.", "bnneck.", 1)] = v
    missing, unexpected = m.load_state_dict(new, strict=False)
    assert not unexpected, unexpected
    assert all(k in ("mean", "std") for k in missing), missing
    if lora_path:
        d = m.dim
        blocks = {"q": range(0, d), "k": range(d, 2 * d), "v": range(2 * d, 3 * d)}
        qkv = [list(blocks[c]) for c in qkv_groups]
        n = 0
        for k in lsd:
            if not k.endswith(".lora_A"):
                continue
            pre = k[:-len(".lora_A")]
            lin = m.get_submodule(pre.replace("module.", "").replace("base.", "vit.", 1))
            delta = (_lora_delta(lsd, pre, alpha, qkv, 3 * d) if pre.endswith("attn.qkv")
                     else _lora_delta(lsd, pre, alpha))
            lin.weight.data += delta.to(lin.weight.dtype)
            n += 1
        print(f"merged {n} LoRA layers from {lora_path}")
    return m


def convert(a):
    from reid.model import save_model
    m = to_reidnet(a.base, a.lora, a.alpha, a.qkv_groups)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    save_model(m, a.out, extra=dict(official_base=a.base, official_lora=a.lora, source=OFFICIAL_COMMIT))
    print("saved", a.out)


# ---------------------------------------------------------------------------------------------------- check
def check(a):
    """Same images through the official model (their make_model + loralib) and our converted checkpoint."""
    import torch
    import torch.nn.functional as F
    import torchvision.transforms as T
    from PIL import Image
    from reid.model import load_model
    from reid.utils import load_json
    repo = os.path.abspath(a.repo)
    items = load_json(a.split)["query"][:a.n]
    x01 = torch.stack([T.ToTensor()(T.Resize((256, 128))(Image.open(os.path.join(a.data_root, it["path"]))
                                                         .convert("RGB"))) for it in items]).cuda()
    ours = load_model(a.ckpt, "cuda").eval()
    with torch.no_grad():
        f_ours = ours(x01)["feat"].float()
    cwd = os.getcwd()
    os.chdir(repo)
    sys.path.insert(0, repo)
    from config import cfg
    from model import make_model
    import loralib as lora
    cfg.merge_from_file(a.config)
    cfg.merge_from_list(["MODEL.PRETRAIN_PATH", os.path.join(cwd, "weights/jx_vit_base_p16_224-80ecf9dd.pth")])
    m = make_model(cfg, num_class=a.num_classes, camera_num=0, view_num=0)
    m.load_param(os.path.join(cwd, a.base))
    if a.lora:
        m.load_state_dict(torch.load(os.path.join(cwd, a.lora), map_location="cpu"), strict=False)
    os.chdir(cwd)
    m = m.cuda().eval()  # loralib merges LoRA into the weights here
    with torch.no_grad():
        f_off = m((x01 - 0.5) / 0.5).float()
    cos = F.cosine_similarity(f_ours, f_off, dim=1)
    rel = (f_ours - f_off).norm(dim=1) / f_off.norm(dim=1)
    print(f"check n={len(items)} cos min {cos.min():.6f} mean {cos.mean():.6f}  rel-L2 max {rel.max():.2e}")
    assert cos.min() > 0.9999, "converted model does not match the official one"
    del lora


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("patch")
    p.add_argument("--repo", required=True)
    p = sub.add_parser("split")
    p.add_argument("--repo", required=True)
    p.add_argument("--dataset", choices=list(N_PRETRAIN), required=True)
    p.add_argument("--data_root", default="data")
    p.add_argument("--out", required=True)
    for name in ("convert", "check"):
        p = sub.add_parser(name)
        p.add_argument("--base", required=True)
        p.add_argument("--lora", default=None)
        p.add_argument("--alpha", type=float, default=32.0)
        p.add_argument("--qkv_groups", default="qv", help="LORA.Q / LORA.K / LORA.V layers enabled in the fused qkv")
    sub.choices["convert"].add_argument("--out", required=True)
    c = sub.choices["check"]
    c.add_argument("--ckpt", required=True, help="our converted checkpoint")
    c.add_argument("--repo", required=True)
    c.add_argument("--config", required=True, help="official config, relative to --repo")
    c.add_argument("--split", required=True)
    c.add_argument("--data_root", default="data")
    c.add_argument("--num_classes", type=int, default=50)
    c.add_argument("--n", type=int, default=64)
    a = ap.parse_args()
    {"patch": patch, "split": split, "convert": convert, "check": check}[a.cmd](a)


if __name__ == "__main__":
    main()
