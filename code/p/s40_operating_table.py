# -*- coding: utf-8 -*-
"""S40: review-budget operating table on the same-match control (Exp 19, mask P) — 2026-11-30.

No threshold: chunks (training-unit, 26 stride-8 windows; 5-fold ensemble mean score, results_p/unit_eval_p.json) of the
sanctioned player's rounds (S) and the three control players' rounds (C1-C3) in M1/M2 are ranked by score, and the top k%
are "reviewed". Reported per budget k: share of S chunks reviewed (recall), S rounds with >= 1 reviewed chunk, share of
control chunks reviewed, and precision (S share among reviewed). Player level: within each match, players ranked by the
mean of their round scores. Caveat (stated in the output): S is 1 of 4 players here, so precision reflects a 25%-player
prevalence, far above any real one; n = 2 matches.
Output: results_p/operating_table_p.json
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from v3_common import V3_DIR, BASE_DIR  # noqa: E402

BUDGETS = [0.05, 0.10, 0.20, 0.30, 0.50]


def main():
    U = json.load(open(os.path.join(V3_DIR, "results_p", "unit_eval_p.json"), encoding="utf-8"))["heads"]
    meta = json.load(open(os.path.join(BASE_DIR, "continuous_eval_data", "results", "cheat_metadata_all24.json"), encoding="utf-8"))
    match_of = {m["id"]: m["match"].split("_")[0] for m in meta}
    out = {"design": __doc__.strip(), "heads": {}}
    for h, d in U.items():
        rows = [r for r in d["rows"] if r["group"] in ("cheat", "ctrl")]
        ch = []   # (score, is_S, round_id)
        for r in rows:
            for s in r["clips"]:
                ch.append((s, r["group"] == "cheat", r["id"]))
        ch.sort(key=lambda t: -t[0]); n = len(ch); nS = sum(t[1] for t in ch); nC = n - nS
        S_rounds = {r["id"] for r in rows if r["group"] == "cheat"}
        tab = []
        for b in BUDGETS:
            top = ch[:int(np.ceil(b * n))]; tS = sum(t[1] for t in top)
            tab.append({"budget": b, "reviewed_chunks": len(top), "S_chunk_recall": tS / nS,
                        "S_rounds_hit": len({t[2] for t in top if t[1]}), "S_rounds": len(S_rounds),
                        "ctrl_chunk_share_reviewed": (len(top) - tS) / nC, "precision": tS / len(top)})
        players = {}
        for r in rows:
            if r["group"] == "cheat":
                key = (match_of[r["id"]], "S")
            else:
                _, mm, role, _ = r["id"].split("_"); key = (mm, role)
            players.setdefault(key, []).append(r["round_score"])
        rank = {}
        for mm in sorted({k[0] for k in players}):
            order = sorted([k for k in players if k[0] == mm], key=lambda k: -np.mean(players[k]))
            rank[mm] = {"S_rank": [k[1] for k in order].index("S") + 1, "n_players": len(order),
                        "player_means": {k[1]: float(np.mean(players[k])) for k in order}}
        out["heads"][h] = {"n_chunks": n, "n_S_chunks": nS, "n_ctrl_chunks": nC, "budget_table": tab, "player_rank": rank,
                           "player_level_exact_p_all_rank1": float(0.25 ** len(rank)) if all(v["S_rank"] == 1 for v in rank.values()) else None}
    json.dump(out, open(os.path.join(V3_DIR, "results_p", "operating_table_p.json"), "w"), indent=1)
    d = out["heads"]["UR_DMU_seg16"]
    print("UR-DMU chunks", d["n_chunks"], "S", d["n_S_chunks"], "ctrl", d["n_ctrl_chunks"])
    for t in d["budget_table"]:
        print(f"  top {t['budget']:.0%}: S recall {t['S_chunk_recall']:.3f}, S rounds {t['S_rounds_hit']}/{t['S_rounds']}, "
              f"ctrl reviewed {t['ctrl_chunk_share_reviewed']:.3f}, precision {t['precision']:.3f}")
    print("  ranks", {m: v["S_rank"] for m, v in d["player_rank"].items()}, "p", d["player_level_exact_p_all_rank1"])
    for h, v in out["heads"].items():
        print(h, [round(t["S_chunk_recall"], 3) for t in v["budget_table"]], {m: x["S_rank"] for m, x in v["player_rank"].items()})


if __name__ == "__main__":
    main()
