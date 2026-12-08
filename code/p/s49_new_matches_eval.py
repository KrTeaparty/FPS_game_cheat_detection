# -*- coding: utf-8 -*-
"""S49: same-match evaluation including newly collected cancelled matches (M6, M7, ...), 2026-12-01.

Per the professor's reply (2026-12-01): analyse the new matches alone and combined with the earlier matches.
Every protocol/mN_recording_metadata.csv (N >= 3) is picked up automatically; M1/M2 come from the original metadata.
Scoring for the MIL heads is identical to s19/s43 (P checkpoints, 5-fold ensemble, 26-window chunks, round mean,
player mean); UR-DMU seg16 is the main head. The normal-only Mahalanobis score (s45 fixed method: internal Normal +
N1/N2 fit, top-10 % player score) is computed as a reference.
Match sets reported: new (M6+), post-model (M3+), all (M1+). For each: S rank per match, k rank-1, one-sided exact
binomial p (null 1/4), player-level AUC (S vs C1-C3); S2 rows reported separately.
Output: results_p/new_matches_eval_p.json
"""
import csv, glob, json, os, re, sys
from math import comb
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import BASE_DIR, V3_DIR, VARIANT, FT1  # noqa: E402
import s19_unit_eval as s19  # noqa: E402
import s7_external as s7  # noqa: E402

assert VARIANT == "p"


class s45:   # same functions as s45_normal_only (copied to avoid the s43 author-key import)
    l2 = staticmethod(lambda x: x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8))

    @staticmethod
    def maha_fit(X, lam=0.1):
        mu = X.mean(0); C = np.cov(X, rowvar=False); C = (1 - lam) * C + lam * np.eye(C.shape[0]) * np.trace(C) / C.shape[0]
        Pm = np.linalg.inv(C); return lambda Z: np.sqrt(np.einsum("ij,jk,ik->i", Z - mu, Pm, Z - mu))
P = os.path.join(V3_DIR, "protocol")
FEAT = os.path.join(V3_DIR, "features", f"{FT1}_s1")
HEADS = s19.HEADS5 + ["Sultani_MIL", "RTFM_official", "MGFN_official"]
MAIN = "UR_DMU_seg16"
ptail = lambda k, n: float(sum(comb(n, i) * 0.25 ** i * 0.75 ** (n - i) for i in range(k, n + 1))) if n else None


def table():
    """rows: (id, match, role, round, group, feature_path)"""
    T = []
    for r in json.load(open(os.path.join(BASE_DIR, "continuous_eval_data", "results", "cheat_metadata_all24.json"), encoding="utf-8")):
        T.append((r["id"], r["match"].split("_")[0], "S", int(r["round"]), "cheat", os.path.join(FEAT, "external", r["id"] + ".npy")))
    for r in json.load(open(os.path.join(P, "ctrl_metadata_clean.json"), encoding="utf-8")):
        T.append((r["id"], r["match"].split("_")[0], r["role"], int(r["round"]), "ctrl", os.path.join(FEAT, "ctrl", r["id"] + ".npy")))
    for f in sorted(glob.glob(os.path.join(P, "m*_recording_metadata.csv")), key=lambda x: int(re.findall(r"m(\d+)_", os.path.basename(x))[0])):
        for r in csv.DictReader(open(f, encoding="utf-8-sig")):
            g = "cheat" if r["role"] in ("S", "S2") else "ctrl"
            T.append((r["id"], r["match"], r["role"], int(r["round"]), g, os.path.join(FEAT, "external" if g == "cheat" else "ctrl", r["id"] + ".npy")))
    for r in csv.DictReader(open(os.path.join(P, "norm_recording_metadata.csv"), encoding="utf-8-sig")):
        T.append((r["id"], r["match"], r["role"], int(r["round"]), "norm", os.path.join(FEAT, "norm", r["id"] + ".npy")))
    return T


def evaluate(ps, matches):
    ranks = {m: sorted([r for r in ("S", "C1", "C2", "C3") if (m, r) in ps], key=lambda r: -ps[(m, r)]).index("S") + 1 for m in matches}
    k = sum(v == 1 for v in ranks.values())
    pos = [ps[(m, "S")] for m in matches]; neg = [ps[(m, r)] for m in matches for r in ("C1", "C2", "C3") if (m, r) in ps]
    s2 = {m: sorted(["S2", "C1", "C2", "C3"], key=lambda r: -ps[(m, r)]).index("S2") + 1 for m in matches if (m, "S2") in ps}
    return {"matches": matches, "S_ranks": ranks, "k_rank1": k, "n": len(matches), "p_one_sided": ptail(k, len(matches)),
            "player_auc": float(roc_auc_score([1] * len(pos) + [0] * len(neg), pos + neg)) if matches else None, "S2_ranks": s2}


def main():
    T = table()
    miss = [t[0] for t in T if not os.path.exists(t[5])]
    assert not miss, f"missing features ({len(miss)}): {miss[:6]}"
    allm = sorted({t[1] for t in T if t[1].startswith("M")}, key=lambda m: int(m[1:]))
    sets = {"new_M6plus": [m for m in allm if int(m[1:]) >= 6], "post_model_M3plus": [m for m in allm if int(m[1:]) >= 3], "all": allm}
    print("matches:", allm, {k: len(v) for k, v in sets.items()}, flush=True)
    feats = [np.load(t[5])[::8] for t in T]
    players = {}
    for i, t in enumerate(T):
        if t[1] in allm:
            players.setdefault((t[1], t[2]), []).append(i)
    out = {"design": __doc__.strip(), "matches": allm, "sets": sets, "heads": {}}
    for h in HEADS:
        nets = s19.load_nets("p", h); pool = s7.HEADS[h][3]
        idx = [i for v in players.values() for i in v]
        rs = {}
        for i in idx:
            c = np.mean([s19.chunk_scores(sc, feats[i], pool) for sc in nets], axis=0); rs[i] = float(c.mean())
        ps = {k: float(np.mean([rs[i] for i in v])) for k, v in players.items()}
        out["heads"][h] = {name: evaluate(ps, ms) for name, ms in sets.items()} | {"player_scores": {f"{m}_{r}": v for (m, r), v in ps.items()}}
        print(h, {name: (r["k_rank1"], r["n"], round(r["p_one_sided"], 4) if r["p_one_sided"] is not None else None) for name, r in out["heads"][h].items() if name in sets}, flush=True)
    # reference: normal-only Mahalanobis (fixed method)
    W = [s45.l2(f.astype(np.float64)) for f in feats]
    I = s45.l2(np.concatenate([np.load(p).astype(np.float64) for p in sorted(glob.glob(os.path.join(V3_DIR, "features", f"{FT1}_s8", "internal", "Normal_*.npy")))]))
    fm = s45.maha_fit(np.concatenate([I] + [W[i] for i, t in enumerate(T) if t[4] == "norm"]))
    ps = {}
    for k, v in players.items():
        c = np.sort(np.concatenate([fm(W[i]) for i in v]))[::-1]; ps[k] = float(c[:max(1, int(np.ceil(0.1 * len(c))))].mean())
    out["maha_reference"] = {name: evaluate(ps, ms) for name, ms in sets.items()} | {"player_scores": {f"{m}_{r}": v for (m, r), v in ps.items()}}
    print("MAHA ref", {name: (r["k_rank1"], r["n"]) for name, r in out["maha_reference"].items() if name in sets}, flush=True)
    json.dump(out, open(os.path.join(V3_DIR, "results_p", "new_matches_eval_p.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
