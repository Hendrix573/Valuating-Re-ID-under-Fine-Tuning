import contextlib
import hashlib
import json
import os
import random
import time

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    """cuda > mps > cpu; override with REID_DEVICE=cpu|mps|cuda."""
    forced = os.environ.get("REID_DEVICE")
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device):
    # bf16 on the 4090; plain fp32 elsewhere (smoke tests on CPU/MPS).
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def load_json(path):
    with open(path) as f:
        return json.load(f)


def save_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def file_tag(path):
    """Cheap identity of a checkpoint file, used as a cache key for reference metrics."""
    st = os.stat(path)
    h = hashlib.md5(f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()
    return h[:10]


class JsonlLogger:
    def __init__(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path

    def log(self, record, echo=True):
        record = dict(record)
        record.setdefault("time", time.strftime("%Y-%m-%d %H:%M:%S"))
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")
        if echo:
            print(json.dumps(record), flush=True)


class WallClock:
    """Stops a run gracefully before the per-run time cap (48h by default)."""

    def __init__(self, max_hours):
        self.start = time.time()
        self.max_s = max_hours * 3600 if max_hours and max_hours > 0 else None

    def hours(self):
        return (time.time() - self.start) / 3600

    def expired(self, margin_s=600):
        return self.max_s is not None and (time.time() - self.start) > self.max_s - margin_s


def infinite(loader):
    while True:
        n = 0
        for batch in loader:
            n += 1
            yield batch
        if n == 0:
            raise RuntimeError("infinite(): loader produced no batches (too few ids/images for batch size?)")
