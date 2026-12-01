"""Numpy / OpenCV only: post-processing, run-length encoding and the pictures shown in the app.
(Same rules as the competition notebook: pixel threshold, relative threshold, minimum area, presence gate, expected-Dice decoding.)"""
import json
import os

import cv2
import numpy as np
import pandas as pd

H, W = 128, 800
CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
COLORS = {"defect_a": (230, 57, 70), "defect_b": (46, 204, 113), "defect_c": (52, 152, 219), "defect_d": (241, 196, 15)}
HERE = os.path.dirname(os.path.abspath(__file__))

# Settings tuned on the 5-fold out-of-fold predictions (pooled OOF score 0.7195, leaderboard 0.71662).
# They are used when postprocess.json (the file written by the notebook) is missing or invalid.
DEFAULT_PP = {
    "defect_a": {"thresh": 0.05, "rel": 0.25, "min_area": 50, "gate": 0.0},
    "defect_b": {"thresh": 0.03, "rel": 0.25, "min_area": 25, "gate": 0.0},
    "defect_c": {"thresh": 0.01, "rel": 0.25, "min_area": 100, "gate": 0.2},
    "defect_d": {"thresh": 0.05, "rel": 0.25, "min_area": 50, "gate": 0.0},
}


def load_pp(path=None):
    path = path or os.path.join(HERE, "postprocess.json")
    try:
        pp = json.load(open(path))
        for c in CLASSES:
            cfg = pp[c]
            if cfg.get("mode") == "edice":
                for k in ("gamma", "egate", "min_area", "gate"):
                    float(cfg[k])
            else:
                for k in ("thresh", "min_area", "gate"):
                    float(cfg[k])
        return pp
    except Exception:
        return json.loads(json.dumps(DEFAULT_PP))


def edice_mask(p, gamma):
    """Per-image cut that maximises the expected Dice: predict the k strongest pixels, k = argmax 2*sum(top-k q)/(k + sum(q)), q = p**gamma."""
    q = p.astype(np.float32).ravel()
    if gamma != 1.0:
        q = q ** gamma
    qs = np.sort(q)[::-1]
    cs = np.cumsum(qs, dtype=np.float64)
    e = 2.0 * cs / (np.arange(1, q.size + 1) + cs[-1])
    i = int(e.argmax())
    return ((q >= qs[i]) & (q > 0)).reshape(p.shape), float(e[i])


def apply_pp(P, C, pp):
    """P (4,H,W) probabilities, C (4,) presence probabilities -> bool masks (4,H,W)."""
    out = np.zeros(P.shape, bool)
    for k, c in enumerate(CLASSES):
        cfg, p = pp[c], P[k]
        if cfg.get("mode") == "edice":
            mask, e = edice_mask(p, float(cfg["gamma"]))
            ok = e >= float(cfg["egate"])
        else:
            rel = float(cfg.get("rel", 0.0))
            thr = max(float(cfg["thresh"]), rel * float(p.max())) if rel > 0 else float(cfg["thresh"])
            mask, ok = p > thr, True
        if ok and mask.sum() >= int(cfg["min_area"]) and C[k] >= float(cfg["gate"]):
            out[k] = mask
    return out


def rle_encode(mask):
    """Competition format: column-major, 1-based 'start length' pairs; a single space for an empty mask."""
    pix = np.concatenate([[0], mask.astype(np.uint8).T.flatten(), [0]])
    runs = np.where(pix[1:] != pix[:-1])[0] + 1
    if len(runs) == 0:
        return " "
    runs[1::2] -= runs[::2]
    return " ".join(map(str, runs))


def rle_decode(rle, h=H, w=W):
    m = np.zeros(h * w, np.uint8)
    if isinstance(rle, str) and rle.strip():
        x = list(map(int, rle.split()))
        for s, l in zip(x[0::2], x[1::2]):
            m[s - 1:s - 1 + l] = 1
    return m.reshape((w, h)).T


def submission_frame(image_id, masks):
    return pd.DataFrame({"ID": range(1, 5), "image_id": image_id, "defect_type": CLASSES,
                         "mask_rle": [rle_encode(masks[k]) for k in range(4)]})


def make_overlay(img_rgb, masks, scale=2):
    big = cv2.resize(img_rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC).astype(np.float32)
    contours = []
    for k, c in enumerate(CLASSES):
        if not masks[k].any():
            continue
        m = cv2.resize(masks[k].astype(np.uint8), (W * scale, H * scale), interpolation=cv2.INTER_NEAREST)
        sel = m > 0
        big[sel] = big[sel] * 0.55 + np.array(COLORS[c], np.float32) * 0.45
        contours.append((m, COLORS[c]))
    big = np.clip(big, 0, 255).astype(np.uint8)
    for m, col in contours:
        cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(big, cnt, -1, col, 1)
    return big


def make_heatmaps(P, scale=2):
    maps = []
    for k, c in enumerate(CLASSES):
        g = np.clip(P[k] * 255.0, 0, 255).astype(np.uint8)
        g = cv2.resize(g, (W * scale, H * scale), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(cv2.applyColorMap(g, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        cv2.putText(rgb, f"{c}  peak {P[k].max():.2f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        maps.append((rgb, f"{c}: probability map"))
    return maps


def result_table(P, C, masks):
    rows = []
    for k, c in enumerate(CLASSES):
        area = int(masks[k].sum())
        rows.append({"Defect type": c, "Result": "DETECTED" if area else "none", "Area (px)": area,
                     "Area (% of image)": round(100.0 * area / (H * W), 2),
                     "Peak probability": round(float(P[k].max()), 3), "Presence score": round(float(C[k]), 3)})
    return pd.DataFrame(rows)


def summary_markdown(masks, note=""):
    found = [CLASSES[k] for k in range(4) if masks[k].any()]
    chips = " ".join(f"<span style='background:rgb{COLORS[c]};color:#000;padding:2px 8px;border-radius:10px'>{c}</span>" for c in found)
    head = f"### {len(found)} defect type(s) detected: {chips}" if found else "### No defect detected"
    return head + (f"\n\n{note}" if note else "")
