"""Download / import pretrained backbone weights into weights/ (no HuggingFace needed).

  python tools/fetch_weights.py                              # all backbones, GitHub via ghfast.top
  python tools/fetch_weights.py --proxy ""                   # no proxy
  python tools/fetch_weights.py --backbones clip --src ViT-B-16.pt   # import a manually downloaded file
  python tools/fetch_weights.py --check                      # verify that timm builds both models

GitHub URLs are prefixed with --proxy (default $GH_PROXY or https://ghfast.top/), other URLs are
tried directly. Files are verified by SHA-256 before use.
"""
import argparse
import hashlib
import os
import shutil
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reid.weights import DEFAULT_PROXY, WEIGHTS, local_path, weights_dir  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dst, timeout=60):
    tmp = dst + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "reid-unlearning-fetch"})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("content-length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 2**20:7.1f} / {total / 2**20:.1f} MB", end="", flush=True)
    print()
    os.replace(tmp, dst)


def finalize(bb, raw):
    """Verify the raw download and write the file timm loads."""
    w = WEIGHTS[bb]
    digest = sha256(raw)
    if not digest.startswith(w["sha256_prefix"]):
        raise RuntimeError(f"{bb}: SHA-256 mismatch ({digest[:16]}..., expected {w['sha256_prefix'][:16]}...)")
    out = local_path(bb)
    if w["kind"] == "openai_jit":
        import torch
        sd = torch.jit.load(raw, map_location="cpu").state_dict()
        sd = {k: v for k, v in sd.items() if k.startswith("visual.")}  # image tower only
        torch.save(sd, out + ".part")
        os.replace(out + ".part", out)
    elif os.path.abspath(raw) != os.path.abspath(out):
        shutil.copyfile(raw, out)
    print(f"[ok] {bb} -> {out}")


def fetch(bb, proxy, src):
    w = WEIGHTS[bb]
    out = local_path(bb)
    if os.path.isfile(out) and not src:
        print(f"[skip] {bb}: {out} exists")
        return True
    if src:
        finalize(bb, src)
        return True
    raw = os.path.join(weights_dir(), "raw_" + os.path.basename(w["urls"][0]))
    for url in w["urls"]:
        full = (proxy + url) if (proxy and "github.com" in url) else url
        print(f"[get] {bb}: {full}")
        try:
            download(full, raw)
            finalize(bb, raw)
            if raw != out and os.path.exists(raw):
                os.remove(raw)
            return True
        except Exception as e:  # noqa: BLE001
            print(f"  failed: {e}")
    print(f"[FAILED] {bb}: download it on a machine with internet access:\n    {w['urls'][0]}\n"
          f"  copy it to the server, then run:\n"
          f"    python tools/fetch_weights.py --backbones {bb} --src <downloaded file>")
    return False


def check(bbs):
    import torch
    from reid.model import ReIDNet
    for bb in bbs:
        m = ReIDNet(bb, 10, pretrained=True)
        with torch.no_grad():
            out = m.eval()(torch.rand(2, 3, 256, 128))
        print(f"[check] {bb}: ok, feat {tuple(out['feat'].shape)}, mean/std {m.mean.flatten().tolist()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", default=list(WEIGHTS), choices=list(WEIGHTS))
    ap.add_argument("--proxy", default=os.environ.get("GH_PROXY", DEFAULT_PROXY))
    ap.add_argument("--src", default=None, help="import a manually downloaded file (one backbone)")
    ap.add_argument("--check", action="store_true", help="only build the models from local weights")
    a = ap.parse_args()
    os.makedirs(weights_dir(), exist_ok=True)
    if a.check:
        check(a.backbones)
        return
    if a.src and len(a.backbones) != 1:
        sys.exit("--src needs exactly one --backbones entry")
    ok = all([fetch(bb, a.proxy, a.src) for bb in a.backbones])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
