"""P-held control for a P-seen split: same targets, forget set, queries and gallery, but every image of the targets
is removed from pretraining, so the original model trained on it has never seen them (the P-unseen situation on
exactly the P-seen identities). Comparing P-seen with P-held isolates the effect of the targets having been learned.

python tools/held_split.py splits/market_seen_t50_s0.json splits/market_held_t50_s0.json
"""
import json
import os
import sys


def main(src, dst):
    s = json.load(open(src))
    assert s["meta"]["protocol"] == "seen", "P-held is derived from a P-seen split"
    tp = {t["pid"] for t in s["targets"]}
    s["pretrain"] = [it for it in s["pretrain"] if it["pid"] not in tp]
    s["meta"] = dict(s["meta"], protocol="held", derived_from=os.path.basename(src), n_pretrain=len(s["pretrain"]),
                     n_pretrain_ids=len({it["pid"] for it in s["pretrain"]}))
    with open(dst, "w") as f:
        json.dump(s, f, indent=1)
    print(json.dumps({k: s["meta"][k] for k in ("protocol", "n_pretrain", "n_pretrain_ids", "n_forget", "n_targets")}))


if __name__ == "__main__":
    main(*sys.argv[1:3])
