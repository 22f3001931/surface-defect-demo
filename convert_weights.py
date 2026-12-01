"""Run this on YOUR machine (the one that has the .pth files or W&B access).

    python convert_weights.py --src "A:\\...\\outputs"          # weights already on disk
    python convert_weights.py --from-wandb                      # download the 6 final models from W&B first

It writes weights/<name>.pt (half the size: float16) and weights/models.json (the list the app loads; the first entry is the
single model used by the two faster modes).  Also copy the notebook's postprocess.json next to app.py if you re-tuned it."""
import argparse, glob, json, os, re, shutil, sys
import torch

FINAL = ["best_resnet34_fold0_hf_s2"] + [f"best_resnet34_fold{f}_pd_s2" for f in range(5)]   # the 6 models of the 0.71662 submission
EXCLUDE = ["scratchunet", "_q10", "_pd3_s3"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")


def from_wandb(dst, entity="22f3001931-dl-genai-project", project="22f3001931-t32026"):
    import wandb
    api = wandb.Api()
    for name in FINAL:
        art = api.artifact(f"{entity}/{project}/weights-{name}:latest")
        art.download(root=dst)
        print("downloaded", name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=None, help="folder with best_*.pth")
    ap.add_argument("--from-wandb", action="store_true")
    ap.add_argument("--all", action="store_true", help="convert every best_*.pth (default: only the 6 final models)")
    a = ap.parse_args()
    src = a.src or os.path.join(os.path.dirname(OUT), "_downloaded")
    if a.from_wandb:
        os.makedirs(src, exist_ok=True); from_wandb(src)
    files = sorted(glob.glob(os.path.join(src, "best_*.pth")))
    files = [f for f in files if not any(x in os.path.basename(f) for x in EXCLUDE)]
    if not a.all:
        files = [f for f in files if os.path.basename(f)[:-4] in FINAL]
    if not files:
        sys.exit(f"no matching best_*.pth in {src}")
    files.sort(key=lambda f: (0 if "fold0_hf" in f else 1, f))        # the strongest single model first
    os.makedirs(OUT, exist_ok=True)
    models = []
    for f in files:
        stem = os.path.basename(f)[:-4]
        sd = torch.load(f, map_location="cpu")
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        sd = {k: (v.half() if v.is_floating_point() else v) for k, v in sd.items()}
        cfg_p = f[:-4] + ".json"
        cfg = json.load(open(cfg_p)) if os.path.exists(cfg_p) else {}
        enc = cfg.get("encoder") or re.match(r"best_(.+?)_fold\d+", stem).group(1)
        scale = cfg.get("scale") or int((re.search(r"_s(\d)(?:_|$)", stem) or [0, 1])[1])
        arch = cfg.get("arch", "Unet")
        if cfg.get("features"):
            sys.exit(f"{stem}: 4-channel 'features' models are not supported by the app")
        torch.save(sd, os.path.join(OUT, stem + ".pt"))
        models.append({"file": stem + ".pt", "arch": arch, "encoder": enc, "scale": scale})
        print(f"{stem}: {arch}/{enc} scale {scale} -> {os.path.getsize(os.path.join(OUT, stem + '.pt')) / 1e6:.0f} MB")
    json.dump(models, open(os.path.join(OUT, "models.json"), "w"), indent=2)
    print(f"\nwrote {len(models)} model(s) + models.json to {OUT}")


if __name__ == "__main__":
    main()
