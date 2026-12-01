"""Copies one example strip per defect type (+ one defect-free strip) from YOUR dataset into ./examples (so the demo has clickable examples).
    python pick_examples.py --data "A:\\...\\data"
Only a handful of images are copied; do not upload the whole competition dataset."""
import argparse, os, shutil
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--per_class", type=int, default=1)
a = ap.parse_args()
d = pd.read_csv(os.path.join(a.data, "train.csv"), keep_default_na=False)
d["has"] = d.mask_rle.str.strip() != ""
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples"); os.makedirs(out, exist_ok=True)
picked = []
for c in ["defect_a", "defect_b", "defect_c", "defect_d"]:
    ids = d[(d.defect_type == c) & d.has].image_id.sample(a.per_class, random_state=1).tolist()
    picked += [(i, c) for i in ids]
any_def = d.groupby("image_id").has.any()
picked.append((any_def[~any_def].sample(1, random_state=1).index[0], "clean"))
for i, tag in picked:
    shutil.copy(os.path.join(a.data, "train", f"{i}.jpg"), os.path.join(out, f"{tag}_{i}.jpg"))
    print("copied", tag, i)
