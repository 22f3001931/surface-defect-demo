"""PyTorch part: loads the trained U-Net members (ResNet34 encoder, input upscaled 2x) and returns the averaged probability maps.
Mirrors the competition notebook: sigmoid probabilities averaged over flip views (test-time augmentation) and over all models."""
import json
import os
import threading
from collections import OrderedDict

try:
    import spaces                                    # Hugging Face ZeroGPU helper (must be imported before torch); absent elsewhere
except Exception:
    spaces = None
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

H, W = 128, 800
MEAN = np.array((0.485, 0.456, 0.406), np.float32)
STD = np.array((0.229, 0.224, 0.225), np.float32)
HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(HERE, "weights")

torch.set_num_threads(max(1, os.cpu_count() or 1))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"      # on ZeroGPU 'cuda' is emulated outside the decorated function
gpu = spaces.GPU(duration=30) if spaces is not None else (lambda fn: fn)   # effect-free on a CPU machine

# (number of models, flip views).  A "view" = the set of axes the input is flipped over (and the output flipped back).
MODES = {
    "Fast: 1 model, no flip TTA": (1, [()]),
    "Standard: 1 model + 3 flip views": (1, [(), (2,), (3,), (2, 3)]),
    "Full: all models + 3 flip views (slow, = Kaggle pipeline)": (None, [(), (2,), (3,), (2, 3)]),
}


class Rescale(nn.Module):
    """Upsample the input by an integer factor, run the network, average the mask logits back to the input size."""

    def __init__(self, net, scale):
        super().__init__()
        self.net, self.scale = net, int(scale)

    def forward(self, x):
        h, w = x.shape[-2:]
        x = F.interpolate(x, scale_factor=self.scale, mode="bilinear", align_corners=False)
        seg, cls = self.net(x)
        return F.interpolate(seg.float(), size=(h, w), mode="area"), cls


def build_model(arch, encoder, scale):
    import segmentation_models_pytorch as smp
    net = getattr(smp, arch)(encoder_name=encoder, encoder_weights=None, in_channels=3, classes=4, activation=None,
                             aux_params=dict(pooling="max", dropout=0.2, classes=4))
    return Rescale(net, scale) if int(scale) != 1 else net


def registry():
    p = os.path.join(WEIGHTS_DIR, "models.json")
    if not os.path.exists(p):
        return []
    return [m for m in json.load(open(p)) if os.path.exists(os.path.join(WEIGHTS_DIR, m["file"]))]


_CACHE, _LOCK = OrderedDict(), threading.Lock()
MAX_CACHED = int(os.environ.get("MAX_CACHED_MODELS", "6"))      # small hosts (e.g. 1-2 GB RAM): set to 1-2


def load_member(spec):
    with _LOCK:
        key = spec["file"]
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
        m = build_model(spec.get("arch", "Unet"), spec["encoder"], spec.get("scale", 1))
        sd = torch.load(os.path.join(WEIGHTS_DIR, key), map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        has_prefix_model = any(k.startswith("net.") for k in m.state_dict())
        has_prefix_ckpt = any(k.startswith("net.") for k in sd)
        if has_prefix_ckpt and not has_prefix_model:
            sd = {k[4:]: v for k, v in sd.items() if k.startswith("net.")}
        elif has_prefix_model and not has_prefix_ckpt:
            sd = {"net." + k: v for k, v in sd.items()}
        m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()})   # weights are stored in fp16
        _CACHE[key] = m.eval().to(DEVICE)
        while len(_CACHE) > MAX_CACHED:                  # least recently used model is dropped (keeps memory low on small hosts)
            _CACHE.popitem(last=False)
        return _CACHE[key]


def preload(all_models=False):
    specs = registry()
    for spec in (specs if all_models else specs[:1]):
        load_member(spec)
    return len(specs)


@gpu
@torch.inference_mode()
def predict_probs(img_rgb, mode, progress=None):
    """img_rgb: uint8 (128, 800, 3)  ->  P (4,128,800) float32, C (4,) float32, info dict."""
    specs = registry()
    if not specs:
        raise RuntimeError("No model weights found in the 'weights' folder (see README: run convert_weights.py and upload).")
    n_models, views = MODES[mode]
    specs = specs[: (n_models or len(specs))]
    x = torch.from_numpy(((img_rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)
    P = torch.zeros(1, 4, H, W, device=DEVICE)
    C = torch.zeros(1, 4, device=DEVICE)
    n = 0
    for i, spec in enumerate(specs):
        model = load_member(spec)
        for dims in views:
            xi = torch.flip(x, dims=list(dims)) if dims else x
            seg, cls = model(xi)
            p = torch.sigmoid(seg.float())
            P += torch.flip(p, dims=list(dims)) if dims else p
            C += torch.sigmoid(cls.float())
            n += 1
        if progress:
            progress((i + 1) / len(specs))
    return (P / n)[0].cpu().numpy(), (C / n)[0].cpu().numpy(), {"models": len(specs), "views": len(views)}
