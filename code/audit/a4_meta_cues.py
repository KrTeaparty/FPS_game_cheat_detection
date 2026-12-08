"""A4: non-pixel cues from metadata: map (OOF target encoding), clips per match, clip index within match
(highlight order number from file name), map x class interplay."""
import csv, json, os, sys, collections
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from au_common import *
from sklearn.metrics import roc_auc_score
keys, y, folds, grp, mat = pd_index()
rows = {r["match_id"]: r for r in csv.DictReader(open(os.path.join(BASE, "revision_results", "metadata_audit", "match_player_metadata_list.csv"), encoding="utf-8-sig"))}
mp = np.array([rows[m]["cs2_map"] for m in mat])
def te(v):
    s = np.zeros(len(y)); u = np.unique(v)
    for tr, tt in folds:
        rate = {c: (y[tr][v[tr] == c].mean() if (v[tr] == c).any() else y[tr].mean()) for c in u}
        s[tt] = [rate[c] for c in v[tt]]
    return float(roc_auc_score(y, s))
cnt = collections.Counter(mat); npm = np.array([cnt[m] for m in mat], float)
idx = np.array([int(n.split("-")[1]) for _, _, n in keys], float)
rel = np.array([i / max(idx[mat == m]) for i, m in zip(idx, mat)])
out = {"map_oof_target_enc_auc": round(te(mp), 4),
       "map_clip_counts": {c: dict(collections.Counter(mp[y == c]).most_common()) for c in (0, 1)},
       "clips_per_match_auc": auc1(y, npm), "clips_per_match_median": [float(np.median([cnt[m] for m in set(mat[y == c])])) for c in (0, 1)],
       "clip_index_auc": auc1(y, idx), "clip_index_rel_auc": auc1(y, rel)}
json.dump(out, open(os.path.join(OUT, "a4_meta_cues.json"), "w"), indent=1); print(json.dumps(out, indent=1))
