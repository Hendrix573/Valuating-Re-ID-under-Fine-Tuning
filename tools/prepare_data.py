"""Extract the raw archives into <data_root>/<dataset>/ with a fixed layout:

  data/market1501/{bounding_box_train,bounding_box_test,query}
  data/msmt17/{mask_train_v2,mask_test_v2,list_*.txt}
  data/occluded_reid/{whole_body_images,occluded_body_images}
  data/cuhk03np/{labeled,detected}/...          (if the archive is valid)

Archives are treated as untrusted: members with absolute paths or '..' are skipped, as are
__MACOSX / .DS_Store entries. Broken archives (e.g. an all-zero cuhk03-np.zip, or a git-lfs
pointer instead of prcc.tar.gz) are reported and skipped.
"""
import argparse
import os
import shutil
import tarfile
import zipfile

JOBS = [
    # (dataset dir, archive relative to raw root, top-level folder inside the archive or None)
    ("market1501", "Market-1501-v15.09.15.zip", "Market-1501-v15.09.15"),
    ("msmt17", "MSMT17_V2.zip", "MSMT17_V2"),
    ("occluded_reid", "Occluded-REID/Occluded_REID.zip", None),
    ("cuhk03np", "cuhk03-np.zip", "cuhk03-np"),
    ("prcc", "PRCC/prcc.tar.gz", None),
]


def _safe(name):
    parts = name.replace("\\", "/").split("/")
    return not (name.startswith("/") or ".." in parts or "__MACOSX" in parts or parts[-1] == ".DS_Store")


def extract_zip(path, dest, top):
    with zipfile.ZipFile(path) as z:
        n = 0
        for info in z.infolist():
            name = info.filename
            if not _safe(name):
                continue
            if top:
                if not name.startswith(top + "/"):
                    continue
                name = name[len(top) + 1:]
            if not name:
                continue
            out = os.path.join(dest, name)
            if info.is_dir():
                os.makedirs(out, exist_ok=True)
                continue
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with z.open(info) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
            n += 1
    return n


def extract_tar(path, dest):
    with tarfile.open(path) as t:
        members = [m for m in t.getmembers() if _safe(m.name) and (m.isfile() or m.isdir())]
        t.extractall(dest, members=members)
    return len(members)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_root", default="../raw_datasets")
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    for ds, rel, top in JOBS:
        if a.only and ds not in a.only:
            continue
        src = os.path.join(a.raw_root, rel)
        dest = os.path.join(a.data_root, ds)
        if not os.path.exists(src):
            print(f"[skip] {ds}: {src} not found")
            continue
        if os.path.isdir(dest) and os.listdir(dest):
            print(f"[skip] {ds}: {dest} already exists")
            continue
        try:
            if zipfile.is_zipfile(src):
                n = extract_zip(src, dest, top)
            elif tarfile.is_tarfile(src):
                n = extract_tar(src, dest)
            else:
                with open(src, "rb") as f:
                    head = f.read(64)
                hint = "git-lfs pointer, run `git lfs pull`" if head.startswith(b"version https://git-lfs") else \
                    "corrupted / incomplete download"
                print(f"[BROKEN] {ds}: {src} is not a valid archive ({hint})")
                continue
        except Exception as e:  # noqa: BLE001
            print(f"[BROKEN] {ds}: {e}")
            shutil.rmtree(dest, ignore_errors=True)
            continue
        if n == 0:
            print(f"[BROKEN] {ds}: {src} contains no extractable files (corrupted / incomplete download?)")
            shutil.rmtree(dest, ignore_errors=True)
            continue
        print(f"[ok] {ds}: {n} files -> {dest}")


if __name__ == "__main__":
    main()
