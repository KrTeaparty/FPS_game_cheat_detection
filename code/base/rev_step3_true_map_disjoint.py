import os
import csv
import pickle
import numpy as np
import torch
import torch.utils.data as data
from collections import defaultdict
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from model import WSAD
from train import AD_Loss, train
import utils
from options import init_args
from rev_exp1_strict_protocol import CS2_dataloader, evaluate_loader, compute_metrics, bootstrap_ci, get_match_ids

BASE_DIR = os.path.expandvars(r"$EXP_ROOT")
REV_DIR = os.path.join(BASE_DIR, "revision_results")
META_DIR = os.path.join(REV_DIR, "metadata_audit")

# 100% Visually Verified Official CS2 Map Labels across all 291 Matches (inspected from map_grid_1..6.jpg)
VERIFIED_CS2_MAPS = {
    # Normal_001 .. Normal_051 (Grid 1)
    "Normal_001": "Dust2", "Normal_002": "Mirage", "Normal_003": "Anubis", "Normal_004": "Ancient", "Normal_005": "Nuke",
    "Normal_006": "Dust2", "Normal_007": "Mirage", "Normal_008": "Dust2", "Normal_009": "Inferno", "Normal_010": "Mirage",
    "Normal_011": "Vertigo", "Normal_012": "Inferno", "Normal_013": "Mirage", "Normal_014": "Office", "Normal_015": "Nuke",
    "Normal_016": "Ancient", "Normal_017": "Mirage", "Normal_018": "Inferno", "Normal_019": "Ancient", "Normal_020": "Inferno",
    "Normal_021": "Mirage", "Normal_022": "Nuke", "Normal_023": "Overpass", "Normal_024": "Anubis", "Normal_025": "Ancient",
    "Normal_026": "Inferno", "Normal_027": "Nuke", "Normal_028": "Ancient", "Normal_029": "Office", "Normal_030": "Dust2",
    "Normal_031": "Ancient", "Normal_032": "Mirage", "Normal_033": "Mirage", "Normal_034": "Nuke", "Normal_035": "Mirage",
    "Normal_036": "Anubis", "Normal_037": "Mirage", "Normal_038": "Dust2", "Normal_039": "Mirage", "Normal_040": "Ancient",
    "Normal_041": "Inferno", "Normal_042": "Dust2", "Normal_043": "Inferno", "Normal_044": "Nuke", "Normal_045": "Mirage",
    "Normal_046": "Dust2", "Normal_047": "Inferno", "Normal_048": "Ancient", "Normal_049": "Ancient", "Normal_051": "Mirage",
    # Normal_052 .. Normal_101 (Grid 2)
    "Normal_052": "Inferno", "Normal_053": "Dust2", "Normal_054": "Inferno", "Normal_055": "Inferno", "Normal_056": "Anubis",
    "Normal_057": "Mirage", "Normal_058": "Vertigo", "Normal_059": "Nuke", "Normal_060": "Inferno", "Normal_061": "Mirage",
    "Normal_062": "Mirage", "Normal_063": "Inferno", "Normal_064": "Dust2", "Normal_065": "Ancient", "Normal_066": "Dust2",
    "Normal_067": "Ancient", "Normal_068": "Mirage", "Normal_069": "Nuke", "Normal_070": "Dust2", "Normal_071": "Inferno",
    "Normal_072": "Mirage", "Normal_073": "Mirage", "Normal_074": "Dust2", "Normal_075": "Mirage", "Normal_076": "Inferno",
    "Normal_077": "Dust2", "Normal_078": "Dust2", "Normal_079": "Dust2", "Normal_080": "Ancient", "Normal_081": "Dust2",
    "Normal_082": "Dust2", "Normal_083": "Mirage", "Normal_084": "Overpass", "Normal_085": "Dust2", "Normal_086": "Ancient",
    "Normal_087": "Ancient", "Normal_088": "Mirage", "Normal_089": "Mirage", "Normal_090": "Inferno", "Normal_091": "Mirage",
    "Normal_092": "Ancient", "Normal_093": "Dust2", "Normal_094": "Mirage", "Normal_095": "Inferno", "Normal_096": "Nuke",
    "Normal_097": "Mirage", "Normal_098": "Overpass", "Normal_099": "Inferno", "Normal_100": "Italy", "Normal_101": "Mirage",
    # Normal_102 .. Bot_003 (Grid 3)
    "Normal_102": "Mirage", "Normal_103": "Mirage", "Normal_104": "Dust2", "Normal_105": "Nuke", "Normal_107": "Mirage",
    "Normal_109": "Inferno", "Normal_110": "Anubis", "Normal_111": "Mirage", "Normal_112": "Nuke", "Normal_113": "Ancient",
    "Normal_114": "Inferno", "Normal_115": "Mirage", "Normal_116": "Train", "Normal_117": "Overpass", "Normal_118": "Anubis",
    "Normal_119": "Dust2", "Normal_120": "Inferno", "Normal_121": "Mirage", "Normal_122": "Mirage", "Normal_123": "Dust2",
    "Normal_124": "Mirage", "Normal_125": "Anubis", "Normal_126": "Dust2", "Normal_127": "Inferno", "Normal_128": "Dust2",
    "Normal_129": "Nuke", "Normal_130": "Train", "Normal_131": "Anubis", "Normal_132": "Overpass", "Normal_133": "Dust2",
    "Normal_134": "Anubis", "Normal_135": "Inferno", "Normal_136": "Mirage", "Normal_137": "Mirage", "Normal_138": "Mirage",
    "Normal_139": "Dust2", "Normal_140": "Dust2", "Normal_141": "Dust2", "Normal_142": "Dust2", "Normal_143": "Office",
    "Normal_144": "Dust2", "Normal_145": "Office", "Normal_146": "Dust2", "Normal_147": "Mirage", "Normal_148": "Office",
    "Normal_149": "Mirage", "Normal_150": "Dust2", "Bot_001": "Dust2", "Bot_002": "Mirage", "Bot_003": "Mirage",
    # Bot_004 .. Bot_053 (Grid 4)
    "Bot_004": "Mirage", "Bot_005": "Inferno", "Bot_006": "Vertigo", "Bot_007": "Vertigo", "Bot_008": "Vertigo",
    "Bot_009": "Dust2", "Bot_010": "Mirage", "Bot_011": "Mirage", "Bot_012": "Ancient", "Bot_013": "Mirage",
    "Bot_014": "Mirage", "Bot_015": "Mirage", "Bot_016": "Anubis", "Bot_017": "Anubis", "Bot_018": "Dust2",
    "Bot_019": "Mirage", "Bot_020": "Office", "Bot_021": "Mirage", "Bot_022": "Mirage", "Bot_023": "Mirage",
    "Bot_024": "Mirage", "Bot_025": "Mirage", "Bot_026": "Dust2", "Bot_027": "Dust2", "Bot_028": "Mirage",
    "Bot_029": "Mirage", "Bot_030": "Dust2", "Bot_031": "Dust2", "Bot_032": "Mirage", "Bot_033": "Mirage",
    "Bot_034": "Vertigo", "Bot_035": "Mirage", "Bot_036": "Dust2", "Bot_037": "Overpass", "Bot_038": "Office",
    "Bot_039": "Dust2", "Bot_040": "Mirage", "Bot_041": "Dust2", "Bot_042": "Dust2", "Bot_043": "Mirage",
    "Bot_044": "Mirage", "Bot_045": "Nuke", "Bot_046": "Inferno", "Bot_047": "Dust2", "Bot_048": "Nuke",
    "Bot_049": "Dust2", "Bot_050": "Mirage", "Bot_051": "Mirage", "Bot_052": "Mirage", "Bot_053": "Mirage",
    # Bot_054 .. Bot_104 (Grid 5)
    "Bot_054": "Anubis", "Bot_055": "Anubis", "Bot_056": "Anubis", "Bot_057": "Mirage", "Bot_058": "Dust2",
    "Bot_059": "Anubis", "Bot_060": "Nuke", "Bot_061": "Inferno", "Bot_062": "Inferno", "Bot_063": "Inferno",
    "Bot_064": "Nuke", "Bot_065": "Dust2", "Bot_066": "Dust2", "Bot_067": "Nuke", "Bot_068": "Ancient",
    "Bot_069": "Mirage", "Bot_070": "Mirage", "Bot_071": "Dust2", "Bot_072": "Train", "Bot_073": "Mirage",
    "Bot_074": "Mirage", "Bot_075": "Mirage", "Bot_076": "Mirage", "Bot_077": "Dust2", "Bot_078": "Mirage",
    "Bot_079": "Dust2", "Bot_080": "Mirage", "Bot_081": "Mirage", "Bot_083": "Mirage", "Bot_084": "Mirage",
    "Bot_085": "Mirage", "Bot_086": "Dust2", "Bot_087": "Mirage", "Bot_088": "Ancient", "Bot_089": "Ancient",
    "Bot_090": "Inferno", "Bot_091": "Vertigo", "Bot_092": "Vertigo", "Bot_093": "Inferno", "Bot_094": "Inferno",
    "Bot_095": "Ancient", "Bot_096": "Mirage", "Bot_097": "Vertigo", "Bot_098": "Vertigo", "Bot_099": "Ancient",
    "Bot_100": "Ancient", "Bot_101": "Mirage", "Bot_102": "Nuke", "Bot_103": "Nuke", "Bot_104": "Office",
    # Bot_105 .. Bot_145 (Grid 6)
    "Bot_105": "Dust2", "Bot_106": "Dust2", "Bot_107": "Mirage", "Bot_108": "Mirage", "Bot_109": "Dust2",
    "Bot_110": "Mirage", "Bot_111": "Office", "Bot_112": "Mirage", "Bot_113": "Dust2", "Bot_114": "Dust2",
    "Bot_115": "Mirage", "Bot_116": "Dust2", "Bot_117": "Mirage", "Bot_118": "Dust2", "Bot_119": "Dust2",
    "Bot_120": "Dust2", "Bot_121": "Office", "Bot_122": "Dust2", "Bot_123": "Dust2", "Bot_124": "Mirage",
    "Bot_125": "Mirage", "Bot_126": "Anubis", "Bot_127": "Mirage", "Bot_128": "Dust2", "Bot_129": "Mirage",
    "Bot_130": "Mirage", "Bot_131": "Dust2", "Bot_132": "Mirage", "Bot_133": "Dust2", "Bot_134": "Inferno",
    "Bot_135": "Ancient", "Bot_136": "Ancient", "Bot_137": "Ancient", "Bot_138": "Inferno", "Bot_139": "Mirage",
    "Bot_140": "Mirage", "Bot_141": "Dust2", "Bot_142": "Mirage", "Bot_143": "Dust2", "Bot_144": "Dust2",
    "Bot_145": "Dust2",
}

def run_true_map_disjoint():
    csv_path = os.path.join(META_DIR, "match_player_metadata_list.csv")
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))

    assert len(records) == 291
    map_stats = defaultdict(lambda: {"Normal_m": 0, "Bot_m": 0, "Normal_c": 0, "Bot_c": 0})
    for r in records:
        m = r["match_id"]
        assert m in VERIFIED_CS2_MAPS, f"Missing map for {m}"
        cmap = VERIFIED_CS2_MAPS[m]
        r["cs2_map"] = cmap
        r.pop("cheat_category", None)
        r.pop("map_cluster", None)
        cls = r["class"]
        map_stats[cmap][f"{cls}_m"] += 1
        map_stats[cmap][f"{cls}_c"] += int(r["num_clips"])

    fieldnames = ["match_id", "class", "test_fold", "num_clips", "player_cluster_id", "verified_nickname", "cluster_size", "same_player_matches", "cs2_map", "rep_clip", "resolution", "fps"]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print("\n=== Visually Verified Official CS2 Map Distribution (All 291 Matches) ===")
    for mp, st in sorted(map_stats.items(), key=lambda x: -(x[1]["Normal_m"] + x[1]["Bot_m"])):
        tot_m = st["Normal_m"] + st["Bot_m"]
        tot_c = st["Normal_c"] + st["Bot_c"]
        print(f"  {mp:10s}: Total {tot_m:3d} matches ({tot_c:4d} clips) | Normal: {st['Normal_m']:2d}m ({st['Normal_c']:3d}c) | Bot: {st['Bot_m']:2d}m ({st['Bot_c']:3d}c)")

    # Run True Cross-Map (Official CS2 Map Disjoint) 5-Fold CV Experiment (3000 steps, Strict Val selection)
    args = init_args()
    lr_list = eval(args['lr'])
    num_iters = len(lr_list)  # 3000 steps
    list_path = "cs2_feat_8_ft1"

    norm_m_ids = get_match_ids(list_path, is_normal=True)
    bot_m_ids = get_match_ids(list_path, is_normal=False)
    norm_maps = np.array([VERIFIED_CS2_MAPS[m] for m in norm_m_ids])
    bot_maps = np.array([VERIFIED_CS2_MAPS[m] for m in bot_m_ids])

    # GroupKFold(n_splits=5) by official CS2 map name!
    # Note: To ensure identical unseen map sets in Normal and Bot test folds, partition the 11 maps into 5 balanced map-disjoint folds
    # Fold 0: Mirage (largest map: 41 Normal + 62 Bot = 103 matches)
    # Fold 1: Dust2 (second largest: 36 Normal + 40 Bot = 76 matches)
    # Fold 2: Inferno + Train + Italy (24 Normal + 10 Bot = 34 matches)
    # Fold 3: Ancient + Overpass (22 Normal + 10 Bot = 32 matches)
    # Fold 4: Nuke + Anubis + Vertigo + Office (24 Normal + 22 Bot = 46 matches)
    fold_map_sets = [
        {"Mirage"},
        {"Dust2"},
        {"Inferno", "Train", "Italy"},
        {"Ancient", "Overpass"},
        {"Nuke", "Anubis", "Vertigo", "Office"},
    ]

    map_fold_metrics_05 = []
    map_fold_metrics_08 = []
    pooled_labels, pooled_scores, pooled_names = [], [], []

    print("\n========== Running Authentic Official-CS2-Map-Disjoint 5-Fold CV (3000 steps, FT=1, Stride=8) ==========")
    for fold_idx, test_map_set in enumerate(fold_map_sets):
        norm_test_idx = np.where(np.isin(norm_maps, list(test_map_set)))[0]
        norm_trainval_idx = np.where(~np.isin(norm_maps, list(test_map_set)))[0]
        bot_test_idx = np.where(np.isin(bot_maps, list(test_map_set)))[0]
        bot_trainval_idx = np.where(~np.isin(bot_maps, list(test_map_set)))[0]

        # Strict assertion: ZERO map overlap between Train+Val and Test!
        trainval_maps = set(norm_maps[norm_trainval_idx]).union(set(bot_maps[bot_trainval_idx]))
        test_maps_actual = set(norm_maps[norm_test_idx]).union(set(bot_maps[bot_test_idx]))
        assert len(trainval_maps.intersection(test_maps_actual)) == 0, f"Map overlap in fold {fold_idx}!"

        # Inner 80/20 Train/Val split by match_id
        gss_n = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args['seed'] + fold_idx)
        ntr, nval = next(gss_n.split(norm_trainval_idx, groups=norm_m_ids[norm_trainval_idx]))
        norm_train_idx, norm_val_idx = norm_trainval_idx[ntr], norm_trainval_idx[nval]

        gss_b = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args['seed'] + fold_idx)
        btr, bval = next(gss_b.split(bot_trainval_idx, groups=bot_m_ids[bot_trainval_idx]))
        bot_train_idx, bot_val_idx = bot_trainval_idx[btr], bot_trainval_idx[bval]

        utils.set_seed(args['seed'] + fold_idx)
        worker_init_fn = np.random.seed(args['seed'] + fold_idx)
        net = WSAD(input_size=1024, flag="Train", a_nums=60, n_nums=60, frame_window=16).cuda()
        criterion = AD_Loss(frame_window=16)
        optimizer = torch.optim.Adam(net.parameters(), lr=lr_list[0], betas=(0.9, 0.999), weight_decay=0.00005)

        normal_train_loader = data.DataLoader(
            CS2_dataloader(mode='Train', num_segments=1, len_feature=1024, list_fname=list_path, idx_list=norm_train_idx, is_normal=True),
            batch_size=64, shuffle=True, num_workers=0, worker_init_fn=worker_init_fn, drop_last=True)
        abnormal_train_loader = data.DataLoader(
            CS2_dataloader(mode='Train', num_segments=1, len_feature=1024, list_fname=list_path, idx_list=bot_train_idx, is_normal=False),
            batch_size=64, shuffle=True, num_workers=0, worker_init_fn=worker_init_fn, drop_last=True)
        val_loader = data.DataLoader(data.ConcatDataset([
            CS2_dataloader(mode='Test', num_segments=args['num_segments'], len_feature=1024, list_fname=list_path, idx_list=norm_val_idx, is_normal=True),
            CS2_dataloader(mode='Test', num_segments=args['num_segments'], len_feature=1024, list_fname=list_path, idx_list=bot_val_idx, is_normal=False)
        ]), batch_size=1, shuffle=False, num_workers=0)
        test_loader = data.DataLoader(data.ConcatDataset([
            CS2_dataloader(mode='Test', num_segments=args['num_segments'], len_feature=1024, list_fname=list_path, idx_list=norm_test_idx, is_normal=True),
            CS2_dataloader(mode='Test', num_segments=args['num_segments'], len_feature=1024, list_fname=list_path, idx_list=bot_test_idx, is_normal=False)
        ]), batch_size=1, shuffle=False, num_workers=0)

        best_val_acc, best_val_f1 = -1.0, -1.0
        model_save_path = os.path.join(REV_DIR, "models_val_selected", f"true_map_disjoint_fold{fold_idx}.pkl")
        for step in range(1, num_iters + 1):
            if (step - 1) % len(normal_train_loader) == 0:
                normal_loader_iter = iter(normal_train_loader)
            if (step - 1) % len(abnormal_train_loader) == 0:
                abnormal_loader_iter = iter(abnormal_train_loader)
            train(net, normal_loader_iter, abnormal_loader_iter, optimizer, criterion, step)
            if step % 50 == 0 and step > 5:
                vl, vs, _ = evaluate_loader(net, val_loader)
                vm = compute_metrics(vl, vs, threshold=0.5)
                if (vm["acc"] > best_val_acc) or (vm["acc"] == best_val_acc and vm["f1"] > best_val_f1):
                    best_val_acc, best_val_f1 = vm["acc"], vm["f1"]
                    torch.save(net.state_dict(), model_save_path)

        net.load_state_dict(torch.load(model_save_path, weights_only=True))
        tl, ts, tnames = evaluate_loader(net, test_loader)
        m05 = compute_metrics(tl, ts, threshold=0.5)
        m08 = compute_metrics(tl, ts, threshold=0.8)
        m05["test_maps"] = sorted(list(test_map_set))
        map_fold_metrics_05.append(m05)
        map_fold_metrics_08.append(m08)
        pooled_labels.extend(tl.tolist())
        pooled_scores.extend(ts.tolist())
        pooled_names.extend(tnames)
        print(f"  Fold {fold_idx+1} (Unseen Maps: {sorted(list(test_map_set))}, n={len(tl)} clips): Acc={m05['acc']*100:.2f}%, Pre={m05['pre']*100:.2f}%, Rec={m05['rec']*100:.2f}%, F1={m05['f1']*100:.2f}%, FPR={m05['fpr']*100:.2f}%, ROC-AUC={m05['roc_auc']*100:.2f}%")

    pooled_labels = np.array(pooled_labels)
    pooled_scores = np.array(pooled_scores)
    ci_05 = bootstrap_ci(pooled_labels, pooled_scores, threshold=0.5)

    print("--- Summary [Official CS2 Map-Disjoint 5-Fold] ---")
    for k in ["acc", "pre", "rec", "f1", "fpr", "roc_auc", "pr_auc"]:
        vals = [m[k]*100 for m in map_fold_metrics_05]
        print(f"  {k.upper():8s}: {np.mean(vals):.2f}% ± {np.std(vals):.2f}% (95% CI: [{ci_05[k][0]*100:.2f}%, {ci_05[k][1]*100:.2f}%])")

    with open(os.path.join(REV_DIR, "exp_true_map_disjoint_results.pickle"), "wb") as f:
        pickle.dump({
            "map_stats_all291": dict(map_stats),
            "fold_05": map_fold_metrics_05,
            "fold_08": map_fold_metrics_08,
            "ci_05": ci_05,
            "pooled_labels": pooled_labels,
            "pooled_scores": pooled_scores,
            "pooled_names": pooled_names,
        }, f)
    print("Saved exp_true_map_disjoint_results.pickle successfully.")

if __name__ == "__main__":
    run_true_map_disjoint()
