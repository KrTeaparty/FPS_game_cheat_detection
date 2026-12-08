"""v3 clean rerun: shared preprocessing / extraction utilities.

Two preprocessing modes:
  - "v2": exact replica of rev_step11 Phase B-2 extraction (clip-mean-color HUD fill, x/255, no Kinetics norm).
          Used ONLY for the S0 parity test against stored cs2_feat_8_ft1_hud_masked_v2 features.
  - "v4": as "v3" but with the v4 mask (protocol/MASK_V4_FINAL.json, candidate E).
  - "v3": constant HUD fill (Kinetics mean 0.45*255) + Kinetics normalization ((x/255-0.45)/0.225),
          i.e. masked pixels become exactly 0 after normalization.
"""
import os
import sys

import cv2
import numpy as np
import torch

BASE_DIR = os.path.expandvars(r"$EXP_ROOT")
V3_DIR = os.path.join(BASE_DIR, "rev3_clean_rerun_and_control")
RAW_DIR = os.path.expandvars(r"$REPO_ROOT\raw_data\Preprocessed_match_data")
FT_DIR = os.path.expandvars(r"$REPO_ROOT\raw_data\finetuning_data")
LIST_DIR = os.path.join(BASE_DIR, "list")
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from rev_step7_visual_robustness_audit import HUD_BOXES_NORM  # noqa: E402

# ---- run variant (2026-11-28) ------------------------------------------------------------------------------------
# MASK_VARIANT=v3 (default; reproduces the v3 runs and outputs exactly) | p (adopted mask P, the frozen full run).
# Every script takes feature tags, the Stage-1 checkpoint, the mask mode and the results folder from here.
VARIANT = os.environ.get("MASK_VARIANT", "v3")
assert VARIANT in ("v3", "p"), VARIANT
FT1 = {"v3": "ft1", "p": "ft1p"}[VARIANT]            # fine-tuned backbone feature prefix
FT0 = {"v3": "ft0", "p": "ft0p"}[VARIANT]            # frozen Kinetics backbone feature prefix
MASK_MODE = VARIANT                                  # to_model_tensor mode
STAGE1_CKPT = os.path.join(V3_DIR, "models", "stage1", {"v3": "best_i3d_v3.pth", "p": "best_i3d_p.pth"}[VARIANT])
RESULTS_DIR = os.path.join(V3_DIR, {"v3": "results", "p": "results_p"}[VARIANT])
os.makedirs(RESULTS_DIR, exist_ok=True)


def vtag(tag):
    """'ft1_s8' / 'ft0_s8' / 'ft1_s1' ... -> the current variant's feature tag."""
    bb, s = tag.split("_s")
    return {"ft1": FT1, "ft0": FT0}[bb] + "_s" + s


def check_feature_dir(d):
    """Gate: a feature folder must have been extracted with this variant's mask (and checkpoint for ft1)."""
    if VARIANT == "v3":
        return
    sj = os.path.join(d, "_extract_summary.json")
    assert os.path.exists(sj), f"no _extract_summary.json in {d}"
    import json
    s = json.load(open(sj))
    assert s.get("mask") == MASK_MODE, f"{d}: mask {s.get('mask')} != {MASK_MODE}"
    if s.get("backbone") == "ft1":
        assert os.path.normcase(s["ckpt"]) == os.path.normcase(STAGE1_CKPT), f"{d}: ckpt {s['ckpt']}"


KIN_MEAN = 0.45
KIN_STD = 0.225
HUD_RECTS_224 = [[int(round(224 * v)) for v in b] for b in HUD_BOXES_NORM]  # (y1, y2, x1, x2)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


_MASK_FILES = {"v4": ("MASK_V4_FINAL.json", 12),   # candidate E (59.7%)
               "p": ("MASK_P_FINAL.json", 10)}     # precise HUD mask P (49.2%), adopted 2026-11-27
_MASKS = {}


def mask_rects(mode):
    """frozen masks: list of (y1, y2, x1, x2) at 224."""
    if mode not in _MASKS:
        import json
        fn, n = _MASK_FILES[mode]
        r = json.load(open(os.path.join(V3_DIR, "protocol", fn)))
        assert len(r) == n and all(0 <= a < b <= 224 and 0 <= c < d <= 224 for a, b, c, d in r)
        _MASKS[mode] = r
    return _MASKS[mode]


def mask_v4_rects():
    return mask_rects("v4")


def decode_u8_224(mp4_p, keep_until_frame=None):
    """Identical decode path to rev_step11/rev_step12: cv2 default resize to 224x224, BGR->RGB, uint8."""
    cap = cv2.VideoCapture(mp4_p)
    frames = []
    while True:
        if keep_until_frame is not None and len(frames) >= keep_until_frame:
            break
        ret, frm = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(cv2.resize(frm, (224, 224)), cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        return None
    return np.stack(frames).astype(np.uint8)


def to_model_tensor(clean_u8, mode):
    """uint8 (T,224,224,3) -> float32 (3,T,224,224) on `device`, HUD-masked per `mode`."""
    if mode == "v2":
        mean_rgb_u8 = clean_u8.mean(axis=(0, 1, 2), keepdims=True).astype(np.uint8)
        mean_t = (torch.from_numpy(mean_rgb_u8).to(device, dtype=torch.float32) / 255.0).permute(3, 0, 1, 2).squeeze(1)
        v = (torch.from_numpy(clean_u8).to(device, dtype=torch.float32) / 255.0).permute(3, 0, 1, 2)
        for ry1, ry2, rx1, rx2 in HUD_RECTS_224:
            v[:, :, ry1:ry2, rx1:rx2] = mean_t.unsqueeze(1)
        return v
    if mode in ("v3", "v4", "p"):
        v = (torch.from_numpy(clean_u8).to(device, dtype=torch.float32) / 255.0 - KIN_MEAN) / KIN_STD
        v = v.permute(3, 0, 1, 2).contiguous()
        for ry1, ry2, rx1, rx2 in (HUD_RECTS_224 if mode == "v3" else mask_rects(mode)):
            v[:, :, ry1:ry2, rx1:rx2] = 0.0
        return v
    raise ValueError(mode)


def window_starts(n, stride, v2_tail_rule):
    """16-frame window start indices.

    v2_tail_rule=True replicates rev_step11: starts range(0, n-15, stride) plus an extra tail window
    v[:, -16:] if the last start+8 < n (or zero-padded if n < 16). Returned as list of (start or 'tail').
    v3 (v2_tail_rule=False): plain range(0, n-15, stride); clips shorter than 16 frames are zero-padded once.
    """
    starts = list(range(0, max(0, n - 16 + 1), stride))
    if v2_tail_rule:
        last_c = starts[-1] + 8 if starts else 0
        if not starts or last_c < n:
            starts.append("tail")
    elif not starts:
        starts = ["tail"]
    return starts


def _window(v, s, n):
    if s == "tail":
        if n >= 16:
            return v[:, -16:]
        pad = torch.zeros((3, 16 - n, 224, 224), device=v.device, dtype=v.dtype)
        return torch.cat([v, pad], dim=1)
    return v[:, s:s + 16]


@torch.inference_mode()
def extract_feats(extractor, v, stride, v2_tail_rule=False, batch_size=16, amp=False):
    """Run I3D backbone + pool + fixed fc projection over sliding windows. Returns (n_win, 1024) float32 numpy."""
    n = v.shape[1]
    starts = window_starts(n, stride, v2_tail_rule)
    out = []
    for b0 in range(0, len(starts), batch_size):
        batch = torch.stack([_window(v, s, n) for s in starts[b0:b0 + batch_size]], dim=0)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            bb = extractor.backbone(batch)
            f = extractor.fc(extractor.pool(bb).flatten(1))
        out.append(f.float().cpu())
    return torch.cat(out, dim=0).numpy()


def read_list(list_name, cls):
    with open(os.path.join(LIST_DIR, f"{list_name}_{cls}.list"), "r") as f:
        return [l.strip().split()[0] for l in f if l.strip()]


def clip_mp4_path(clip_name):
    """clip_name like 'Normal_017-11' -> raw mp4 path (read-only original repo)."""
    mid = clip_name.split("-")[0]
    cdir = "Normal_match" if mid.startswith("Normal") else "Bot_match"
    return os.path.join(RAW_DIR, cdir, mid, clip_name + ".mp4")
