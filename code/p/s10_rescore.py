"""S10: re-score all S5 runs from saved fold checkpoints (inference only, no retraining).

(1) Measurement fix: S5 stored float32 sigmoid outputs, which saturate at exactly 1.0 and create large rank ties
    (e.g. ft1_s2 pd fold2: 398 tied clips incl. 48 normals). Here the pre-sigmoid logit is captured with a hook on the
    head's final nn.Sigmoid and the probability is recomputed in float64. Same model, same pooling (full sequence,
    MIL=max / MLP=mean), so Acc@0.50 decisions are unchanged; only rank ties are resolved.
    Integrity: float32(sigmoid64(logit)) must reproduce the stored S5 score for every clip.
(2) [post-hoc, declared] train-consistent pooling: the clip is reduced to the same 16 averaged segments as in training
    (rev_exp1 Train-mode rule) and pooled like the training loss: MIL heads = mean of top-k (k = 16//16+1 = 2),
    Direct MLP = mean.
Output: models/heads/runs_rescored/<tag>.json (same layout as S5 runs + seg16 fields + logit stats)
"""
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, os.path.dirname(__file__))
import s5_heads as s5  # noqa: E402  (sets rx.BASE_DIR = V3_DIR)
from s5_heads import HEADS, SPLIT_SEED, build_splits, ensure_feature_set, rx, r15  # noqa: E402
from v3_common import V3_DIR  # noqa: E402

device = torch.device("cuda")
RUNS = os.path.join(V3_DIR, "models", "heads", "runs")
OUT = os.path.join(V3_DIR, "models", "heads", "runs_rescored")
CK = os.path.join(V3_DIR, "models", "heads", "ckpt")


def seg16(feat, n_seg=16):
    """Exact copy of the rev_exp1 CS2_dataloader Train-mode segment averaging."""
    new = np.zeros((n_seg, feat.shape[1]), dtype=np.float32)
    r = np.linspace(0, len(feat), n_seg + 1, dtype=int)
    for i in range(n_seg):
        new[i] = feat[r[i]:r[i + 1]].mean(0) if r[i] != r[i + 1] else feat[r[i]]
    return new


def rank_score(z, mode):
    """Saturation-free monotone equivalent of the pooled probability.
    r = -log(mean_{sel} (1 - sigmoid(z))) computed in log space; pooled prob = 1 - exp(-r) (r = log 2 <=> p = 0.5).
    mode: 'max' (sel = argmax), 'top2' (sel = two largest), 'mean' (sel = all)."""
    z = np.asarray(z, dtype=np.float64)
    sel = {"max": np.sort(z)[-1:], "top2": np.sort(z)[-2:], "mean": z}[mode]
    a = -np.logaddexp(0.0, sel)  # log(1 - sigmoid(z)) = -softplus(z)
    m = a.max()
    return float(-(m + np.log(np.mean(np.exp(a - m)))))


def last_sigmoid(net):
    """The output-layer Sigmoid of each head (UR-DMU memory units contain other Sigmoids)."""
    for path in ("cls_head.mlp", "cls_head", "head", "net"):  # WSAD/Transformer, RTFM, MGFN, DirectMLP
        m = net
        try:
            for p in path.split("."):
                m = getattr(m, p)
        except AttributeError:
            continue
        if isinstance(m, torch.nn.Sequential) and isinstance(m[-1], torch.nn.Sigmoid):
            return m[-1]
    raise RuntimeError(type(net).__name__)


@torch.inference_mode()
def logits_of(net, hook_store, x):
    hook_store.clear()
    p = net(torch.from_numpy(x).to(device).unsqueeze(0))["frame"].reshape(-1)
    z = hook_store[-1].reshape(-1).double()
    p64 = torch.sigmoid(z)
    assert torch.allclose(p64.float(), p.float(), atol=1e-6), "hooked logit does not reproduce frame score"
    return z.cpu().numpy(), p.float().cpu().numpy()


def rescore(tag):
    out_json = os.path.join(OUT, tag + ".json")
    if os.path.exists(out_json):
        print("[skip]", tag); return
    rec = json.load(open(os.path.join(RUNS, tag + ".json")))
    feat_tag, split, head = rec["feat"], rec["split"], rec["head"]
    list_name = ensure_feature_set(feat_tag)
    rx.CS2_dataloader.feature_cache.clear(); r15._SEG_CACHE.clear()
    ns, bs, ngrp, bgrp = build_splits(list_name, split)
    pool = HEADS[head][3]
    t0 = time.time(); n_dec_change = 0; max_logit = -1e9
    for k, F in enumerate(rec["folds"]):
        (n_tv, n_te), (b_tv, b_te) = ns[k], bs[k]
        a, v = next(GroupShuffleSplit(1, test_size=0.2, random_state=SPLIT_SEED + k).split(n_tv, groups=ngrp[n_tv])); n_val = n_tv[v]
        a, v = next(GroupShuffleSplit(1, test_size=0.2, random_state=SPLIT_SEED + k).split(b_tv, groups=bgrp[b_tv])); b_val = b_tv[v]
        net = HEADS[head][1]().to(device)
        net.load_state_dict(torch.load(os.path.join(CK, tag, f"fold{k}.pkl"), map_location=device, weights_only=True))
        net.eval(); net.flag = "Test"
        store = []
        last_sigmoid(net).register_forward_hook(lambda m, i, o: store.append(i[0].detach()))
        for part, (ni, bi) in (("val", (n_val, b_val)), ("test", (n_te, b_te))):
            ds = [rx.CS2_dataloader("Test", 16, 1024, list_name, ni, is_normal=True),
                  rx.CS2_dataloader("Test", 16, 1024, list_name, bi, is_normal=False)]
            names, full, full_r, s16, s16_r, zmax = [], [], [], [], [], []
            for d in ds:
                for j in range(len(d)):
                    x, y, nm = d[j]
                    z, p32 = logits_of(net, store, x.astype(np.float32))
                    r = rank_score(z, "max" if pool == "max" else "mean")
                    full_r.append(r); full.append(float(-np.expm1(-r)))
                    z16, _ = logits_of(net, store, seg16(x))
                    r16 = rank_score(z16, "top2" if pool == "max" else "mean")
                    s16_r.append(r16); s16.append(float(-np.expm1(-r16)))
                    zmax.append(float(z.max())); names.append(nm)
            assert names == F[f"{part}_names"], f"{tag} fold{k} {part}: clip order differs from S5"
            old = np.array(F[f"{part}_scores"], dtype=np.float64); full = np.array(full)
            assert np.allclose(full.astype(np.float32), old.astype(np.float32), atol=2e-6), f"{tag} fold{k} {part}: rescored != S5"
            n_dec_change += int(((full > 0.5) != (old > 0.5)).sum())
            max_logit = max(max_logit, max(zmax))
            F[f"{part}_scores_f32"] = F[f"{part}_scores"]
            F[f"{part}_scores"] = full.tolist()
            F[f"{part}_scores_rank"] = full_r
            F[f"{part}_scores_seg16"] = s16
            F[f"{part}_scores_seg16_rank"] = s16_r
        del net; torch.cuda.empty_cache()
    rec["rescore"] = {"decision_changes_at_0.5": n_dec_change, "max_logit": max_logit,
                      "note": "float64 sigmoid of captured logits; seg16 = post-hoc train-consistent pooling", "sec": round(time.time() - t0, 1)}
    os.makedirs(OUT, exist_ok=True)
    json.dump(rec, open(out_json, "w"))
    print(f"[done] {tag} dec_changes={n_dec_change} max_logit={max_logit:.1f} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    tags = sorted(f[:-5] for f in os.listdir(RUNS) if f.endswith(".json"))
    if len(sys.argv) > 1:
        tags = [t for t in tags if any(a in t for a in sys.argv[1:])]
    for t in tags:
        rescore(t)
