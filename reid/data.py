"""Dataset parsers, image lists, PK sampler and PIL-level transforms.

Every item is a dict {path, pid, cam} with `path` relative to the data root
(e.g. "market1501/bounding_box_train/0002_c1s1_000451_03.jpg"), so split files
are portable between machines. Test pids are offset so they never collide with
train pids; Market distractors (pid 0000) get DISTRACTOR_PID and junk (-1) is dropped.
"""
import glob
import os
import random
import re
import resource
from collections import defaultdict

import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset, Sampler

# many concurrent loaders (train + sup_ret + eval/attacks) exhaust file descriptors under the default
# 'file_descriptor' strategy ("received 0 items of ancdata", then a DataLoader hang) -> share via files
torch.multiprocessing.set_sharing_strategy("file_system")
# fds still accumulate across the several loaders of one full attack eval; two of them in one process (final model
# + uncached reference) overflow the default soft limit of 1024 -> raise it to the hard limit
_soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
try:
    resource.setrlimit(resource.RLIMIT_NOFILE, (1 << 16 if _hard == resource.RLIM_INFINITY else min(_hard, 1 << 16), _hard))
except (ValueError, OSError):
    pass

TEST_PID_OFFSET = 100000
OREID_PID_OFFSET = 200000
DISTRACTOR_PID = -100

DATASET_DIRS = {
    "market1501": "market1501",
    "msmt17": "msmt17",
    "cuhk03np": "cuhk03np/labeled",  # CUHK03-NP labeled split
    "occluded_reid": "occluded_reid",
    "prcc": "prcc/prcc/rgb",
}
PRCC_CAMS = {"A": 0, "B": 1, "C": 2}  # A/B: same outfit (outfit 0), C: changed outfit (outfit 1)

_MARKET_PAT = re.compile(r"([-\d]+)_c(\d+)")


def _market_style(data_root, base, sub, test):
    items = []
    folder = os.path.join(data_root, base, sub)
    files = sorted(glob.glob(os.path.join(folder, "*.jpg")) + glob.glob(os.path.join(folder, "*.png")))
    if not files:
        raise FileNotFoundError(f"no images under {folder} (did you run tools/prepare_data.py?)")
    for f in files:
        m = _MARKET_PAT.search(os.path.basename(f))
        if m is None:
            continue
        pid, cam = int(m.group(1)), int(m.group(2)) - 1
        if pid == -1:
            continue
        if test:
            pid = DISTRACTOR_PID if pid == 0 else pid + TEST_PID_OFFSET
        items.append(dict(path=os.path.relpath(f, data_root), pid=pid, cam=cam))
    return items


def _msmt_list(data_root, list_name, img_dir, test):
    base = os.path.join(data_root, "msmt17")
    items = []
    with open(os.path.join(base, list_name)) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rel, pid = line.split()
            pid = int(pid)
            # MSMT17_V2 names: <pid>_<idx>_<cam>_<date><time>_<frame>_<n>.jpg, cams 1..15
            cam = int(os.path.basename(rel).split("_")[2]) - 1
            if test:
                pid += TEST_PID_OFFSET
            items.append(dict(path=os.path.join("msmt17", img_dir, rel), pid=pid, cam=cam))
    return items


def _prcc(data_root, sub, test, cam_dir=None):
    """PRCC rgb. train/val: <pid>/<CAM>_cropped_rgbNNN.jpg ; test: <CAM>/<pid>/cropped_rgbNNN.jpg.
    Items carry `outfit` (0 = A/B clothes, 1 = C clothes) for the clothing-change analysis."""
    base = os.path.join(data_root, DATASET_DIRS["prcc"], sub)
    pattern = os.path.join(base, cam_dir, "*", "*.jpg") if cam_dir else os.path.join(base, "*", "*.jpg")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no images under {base} (did you run tools/prepare_data.py --only prcc?)")
    items = []
    for f in files:
        pid = int(os.path.basename(os.path.dirname(f)))
        cam_l = cam_dir or os.path.basename(f)[0]
        cam = PRCC_CAMS[cam_l]
        if test:
            pid += TEST_PID_OFFSET
        items.append(dict(path=os.path.relpath(f, data_root), pid=pid, cam=cam, outfit=int(cam_l == "C")))
    return items


def load_dataset(name, data_root):
    """Returns dict(train, query, gallery) lists of items."""
    if name in ("market1501", "cuhk03np"):
        base = DATASET_DIRS[name]
        return dict(
            train=_market_style(data_root, base, "bounding_box_train", test=False),
            query=_market_style(data_root, base, "query", test=True),
            gallery=_market_style(data_root, base, "bounding_box_test", test=True),
        )
    if name == "msmt17":
        return dict(
            train=_msmt_list(data_root, "list_train.txt", "mask_train_v2", False)
            + _msmt_list(data_root, "list_val.txt", "mask_train_v2", False),
            query=_msmt_list(data_root, "list_query.txt", "mask_test_v2", True),
            gallery=_msmt_list(data_root, "list_gallery.txt", "mask_test_v2", True),
        )
    if name == "prcc":
        # standard PRCC protocol: gallery = test/A, queries = test/B (same clothes) + test/C (changed)
        return dict(
            train=_prcc(data_root, "train", False) + _prcc(data_root, "val", False),
            query=_prcc(data_root, "test", True, "B") + _prcc(data_root, "test", True, "C"),
            gallery=_prcc(data_root, "test", True, "A"),
        )
    raise ValueError(f"unknown dataset {name}")


def load_occluded_reid(data_root):
    """Occluded-REID: {pid: {'whole': [items], 'occ': [items]}}; no camera ids, cams are synthetic."""
    base = os.path.join(data_root, DATASET_DIRS["occluded_reid"])
    out = defaultdict(lambda: {"whole": [], "occ": []})
    for kind, sub in (("whole", "whole_body_images"), ("occ", "occluded_body_images")):
        files = sorted(glob.glob(os.path.join(base, sub, "*", "*.tif")))
        if not files:
            raise FileNotFoundError(f"no images under {os.path.join(base, sub)}")
        for f in files:
            pid = int(os.path.basename(os.path.dirname(f))) + OREID_PID_OFFSET
            out[pid][kind].append(dict(path=os.path.relpath(f, data_root), pid=pid, cam=-1))
    return dict(out)


# ---------------------------------------------------------------- transforms
# All transforms output [0,1] tensors; normalisation happens inside the model so
# that GPU-side views (gray/jitter/crops, see augment.py) operate on raw pixels.

def train_transform(size=(256, 128), erase_p=0.5):
    return T.Compose([
        T.Resize(size, interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(),
        T.Pad(10),
        T.RandomCrop(size),
        T.ToTensor(),
        T.RandomErasing(p=erase_p, value=0.5),
    ])


def strong_transform(size=(256, 128)):
    """'Variation' view used by De-ReID style objectives (RandAugment-derived)."""
    return T.Compose([
        T.Resize(size, interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(),
        T.RandAugment(num_ops=2, magnitude=9),
        T.ColorJitter(0.4, 0.4, 0.4, 0.1),
        T.ToTensor(),
    ])


def test_transform(size=(256, 128)):
    return T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC), T.ToTensor()])


class ImageList(Dataset):
    """items -> {'img', ['img2'], 'pid' (mapped label or raw pid), 'cam', 'idx'}."""

    def __init__(self, items, data_root, transform, transform2=None, label_map=None):
        self.items = items
        self.root = data_root
        self.tf = transform
        self.tf2 = transform2
        self.label_map = label_map

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        img = Image.open(os.path.join(self.root, it["path"])).convert("RGB")
        pid = self.label_map[it["pid"]] if self.label_map is not None else it["pid"]
        out = {"img": self.tf(img), "pid": pid, "cam": it["cam"], "idx": i}
        if self.tf2 is not None:
            out["img2"] = self.tf2(img)
        return out


class PKSampler(Sampler):
    """P identities x K instances per batch (batch_size = P*K); one pass = one epoch."""

    def __init__(self, labels, batch_size, k, seed=0):
        self.k = k
        self.p = batch_size // k
        self.index = defaultdict(list)
        for i, l in enumerate(labels):
            self.index[l].append(i)
        self.pids = list(self.index)
        self.rng = random.Random(seed)
        self._len = None

    def _batches(self):
        chunks = defaultdict(list)
        for pid in self.pids:
            idxs = list(self.index[pid])
            if len(idxs) < self.k:
                idxs = idxs + [self.rng.choice(idxs) for _ in range(self.k - len(idxs))]
            self.rng.shuffle(idxs)
            for s in range(0, len(idxs) - self.k + 1, self.k):
                chunks[pid].append(idxs[s:s + self.k])
        avail = [p for p in self.pids if chunks[p]]
        out = []
        while len(avail) >= self.p:
            sel = self.rng.sample(avail, self.p)
            batch = []
            for pid in sel:
                batch.extend(chunks[pid].pop())
                if not chunks[pid]:
                    avail.remove(pid)
            out.extend(batch)
        return out

    def __iter__(self):
        idx = self._batches()
        self._len = len(idx)
        return iter(idx)

    def __len__(self):
        if self._len is None:
            self._len = len(self._batches())
        return self._len


def make_loader(dataset, batch_size, workers, sampler=None, shuffle=False, drop_last=False, persistent=True):
    # timeout: a stuck worker raises instead of hanging the run forever (seen once on the shared server)
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, sampler=sampler, shuffle=shuffle if sampler is None else False,
        num_workers=workers, pin_memory=torch.cuda.is_available(), drop_last=drop_last,
        persistent_workers=persistent and workers > 0, timeout=600 if workers > 0 else 0,
    )
