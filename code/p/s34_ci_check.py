"""S34: Gate 2 check over result JSONs: every stored 95% CI [lo, hi] must contain its point estimate (audit m4).

Scans results_dir/*.json recursively. A CI is any 2-number list under a key containing "ci". Its point estimate is
the numeric sibling found by, in order: an explicit map (POINT), the key with its "_ci..." suffix removed, "point".
Unmatched CIs are listed (coverage), never silently passed. Percentile bootstrap CIs can exclude the point estimate
for bounded / skewed statistics (e.g. an AUC near 1); every violation is therefore printed with its path so it can be
explained in the text or traced to a units / pairing bug (e.g. fold-mean point next to a pooled CI).
Usage: python s34_ci_check.py [results_dir]   (default: RESULTS_DIR of MASK_VARIANT). Exit 1 if any violation.
Output: <results_dir>/ci_check.json
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import RESULTS_DIR  # noqa: E402

POINT = {"ci95_pp": ["diff_pp"], "roc_ci": ["roc_auc"], "auc_ci": ["auc"], "acc_ci": ["acc"],
         "round_roc_cluster_boot_ci95": ["ens_round_roc", "round_roc"], "round_roc_ci95": ["round_roc"],
         "ens_round_roc_ci95": ["ens_round_roc"], "roc_auc_ci": ["roc_auc"], "pooled_acc_ci": ["pooled_acc", "acc"],
         "pooled_roc_ci": ["pooled_roc", "roc_auc"], "pooled_acc_ci_player": ["pooled_acc", "acc"],
         "pooled_roc_ci_player": ["pooled_roc", "roc_auc"], "rec5_ci": ["rec5"], "rec10_ci": ["rec10"],
         "excess_drop_acc_ci": ["excess_drop_acc_point", "excess_drop_acc"], "excess_drop_roc_ci": ["excess_drop_roc_point", "excess_drop_roc"]}
EPS = 1e-9


def num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def candidates(k, sib):
    c = list(POINT.get(k, []))
    if "_ci" in k:
        b = k[:k.index("_ci")]
        c += [b, b + "_auc"]
        head, _, tail = b.rpartition(".")              # flat report keys: "<run>.acc_ci_player" -> "<run>.pooled_acc"
        if head and tail in ("acc", "roc"):
            c.append(f"{head}.pooled_{tail}")
        flat = {"roc_cluster": "roc", "exp19_chunk": "exp19_chunk_roc",           # flat s9p report keys (2026-11-29)
                "excess_drop_acc": "excess_drop_acc_point", "excess_drop_roc": "excess_drop_roc_point"}
        if head and tail in flat:
            c.append(f"{head}.{flat[tail]}")
    c.append("point")
    c += [s for s in sib if k.startswith("diff") and s.startswith("diff")]
    return c


def point_of(o, k, sib):
    for c in candidates(k, sib):
        if c in sib:
            return c, sib[c]
    m = k.split("_ci")[0]                              # nested: pooled_acc_ci(_player) -> o["pooled"]["acc"]
    if m.startswith("pooled_") and isinstance(o.get("pooled"), dict):
        key = {"pooled_acc": "acc", "pooled_roc": "roc_auc"}.get(m)
        if key in o["pooled"] and num(o["pooled"][key]):
            return f"pooled.{key}", o["pooled"][key]
    if k == "round_roc_cluster_boot_ci95" and isinstance(o.get("primary"), dict):   # exp19(_unit): point = primary.ens_round_roc (2026-11-29)
        if num(o["primary"].get("ens_round_roc")):
            return "primary.ens_round_roc", o["primary"]["ens_round_roc"]
    return None, None


def walk(o, path, rows):
    if isinstance(o, dict):
        for k, v in o.items():
            if "ci" in k.lower() and isinstance(v, list) and len(v) == 2 and all(num(x) for x in v):
                sib = {s: o[s] for s in o if num(o[s])}
                pk, p = point_of(o, k, sib)
                if pk is None:
                    rows["unmatched"].append(f"{path}/{k}")
                else:
                    lo, hi = v[0], v[1]
                    rec = {"path": f"{path}/{k}", "point_key": pk, "point": p, "ci": v}
                    rows["checked"] += 1
                    if not (lo - EPS <= p <= hi + EPS):
                        rows["violations"].append(rec)
            walk(v, f"{path}/{k}", rows)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            walk(v, f"{path}[{i}]", rows)


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else RESULTS_DIR
    out = {"dir": d, "files": {}}
    bad = 0
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        if os.path.basename(f) == "ci_check.json":
            continue
        rows = {"checked": 0, "violations": [], "unmatched": []}
        walk(json.load(open(f, encoding="utf-8")), "", rows)
        if rows["checked"] or rows["unmatched"]:
            out["files"][os.path.basename(f)] = rows
            bad += len(rows["violations"])
            print(f"{os.path.basename(f):45s} checked {rows['checked']:5d}  violations {len(rows['violations']):3d}  unmatched {len(rows['unmatched']):4d}")
            for r in rows["violations"][:10]:
                print(f"    VIOLATION {r['path']}  {r['point_key']}={r['point']:.6g}  ci={[round(x, 6) for x in r['ci']]}")
    out["n_violations"] = bad
    json.dump(out, open(os.path.join(d, "ci_check.json"), "w", encoding="utf-8"), indent=1)
    print("TOTAL violations", bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
