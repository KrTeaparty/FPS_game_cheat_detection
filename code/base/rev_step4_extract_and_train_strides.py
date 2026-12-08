"""
Stride 4 / 2 / 1 : 전체 데이터셋 I3D 특징 실제 추출 + Stride별 전용 UR-DMU 학습 (편법 없음)

- 추출 대상: Stride 8 리스트(list/cs2_feat_8_ft1_*.list)와 '완전히 동일한 클립 / 동일한 순서'
  (gkf_5fold_idx.pickle 의 인덱스가 리스트 줄 번호이므로 순서 보존 필수)
- 추출 절차: 원본 feature_extraction_v2.py 와 동일한 함수(load_video_frames / split_clips / extract_features_from_clips),
  동일한 I3D 가중치(best_i3d_model_v4.pth) 와 동일한 FC 투영(fc_weights.pth)
- 사전 검증: 동일 코드로 Stride 8 특징을 재추출해 기존 cs2_feat_8_ft1 특징과 수치가 일치하는지 확인 후 진행
- 학습/평가: rev_exp1_strict_protocol.py 와 완전히 동일한 Strict Train/Val/Test (3000 steps, Val 기준 체크포인트 선택, Test 1회 평가)
"""
import os
import sys
import shutil
import pickle
import time
import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as data
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit

from feature_extraction_v2 import I3DFeatureExtractor, load_video_frames, split_clips, extract_features_from_clips
from model import WSAD
from train import AD_Loss, train
import utils
from options import init_args
from rev_exp1_strict_protocol import CS2_dataloader, evaluate_loader, compute_metrics, bootstrap_ci, get_match_ids

BASE_DIR = os.path.expandvars(r"$EXP_ROOT")
RAW_DIR = os.path.expandvars(r"$REPO_ROOT\raw_data\Preprocessed_match_data")
REV_DIR = os.path.join(BASE_DIR, "revision_results")
LIST_DIR = os.path.join(BASE_DIR, "list")
FT = 1
device = torch.device("cuda")


def load_local_i3d(ft_flag):
    local_hub = os.path.expandvars(r"$TORCH_HUB_DIR")
    i3d_base = torch.hub.load(local_hub, 'i3d_r50', source='local', pretrained=(ft_flag == 0))
    i3d_base.blocks[-1].proj = nn.Linear(i3d_base.blocks[-1].proj.in_features, 2)
    if ft_flag == 1:
        i3d_base.load_state_dict(torch.load(os.path.join(BASE_DIR, "best_i3d_model_v4.pth"), map_location='cpu', weights_only=True))
    extractor = I3DFeatureExtractor(i3d_base, fc_weights_path=os.path.join(BASE_DIR, "fc_weights.pth")).to(device)
    extractor.eval()
    return extractor


def read_list(stride, cls):
    with open(os.path.join(LIST_DIR, f"cs2_feat_{stride}_ft{FT}_{cls}.list"), "r") as f:
        return [line.strip().split() for line in f if line.strip()]


def npy_to_mp4(npy_path):
    name = os.path.basename(npy_path).replace(".npy", "")
    match_id = name.split("-")[0]
    cls_dir = "Normal_match" if name.startswith("Normal") else "Bot_match"
    return os.path.join(RAW_DIR, cls_dir, match_id, name + ".mp4")


def sanity_check_reproduction(extractor, n_check=6):
    """동일 코드로 Stride 8 특징을 재추출 -> 기존 특징과 비교"""
    print("\n[Sanity check] Re-extracting Stride 8 features and comparing with existing cs2_feat_8_ft1 ...")
    rows = read_list(8, "Bot")[:n_check // 2] + read_list(8, "Normal")[:n_check // 2]
    max_diffs = []
    for row in rows:
        old = np.load(row[0])
        frames = load_video_frames(npy_to_mp4(row[0]))
        clips = split_clips(frames, clip_len=16, stride=8, pad_last=True)
        new = extract_features_from_clips(clips, extractor, device).numpy()
        assert old.shape == new.shape, f"Shape mismatch {row[0]}: {old.shape} vs {new.shape}"
        d = float(np.abs(old - new).max())
        max_diffs.append(d)
        print(f"  {os.path.basename(row[0])}: shape={new.shape}, max|diff|={d:.2e}")
    if max(max_diffs) > 1e-3:
        print("!! Reproduction check FAILED. Aborting so that no inconsistent features are produced.")
        sys.exit(1)
    print("  -> Reproduction OK (existing features are reproduced by this pipeline).")


def extract_stride(extractor, stride):
    out_root = os.path.join(BASE_DIR, f"cs2_feat_{stride}_ft{FT}")
    for cls, cls_dir in [("Normal", "Normal_match"), ("Bot", "Bot_match")]:
        os.makedirs(os.path.join(out_root, cls_dir), exist_ok=True)
        rows8 = read_list(8, cls)
        new_lines = []
        t0 = time.time()
        for i, row in enumerate(rows8):
            name = os.path.basename(row[0])
            save_path = os.path.join(out_root, cls_dir, name)
            if not os.path.exists(save_path):
                frames = load_video_frames(npy_to_mp4(row[0]))
                clips = split_clips(frames, clip_len=16, stride=stride, pad_last=True)
                feat = extract_features_from_clips(clips, extractor, device)
                np.save(save_path, feat.numpy())
            new_lines.append(f"{save_path} {row[1] if len(row) > 1 else ''}".strip())
            if (i + 1) % 100 == 0:
                el = time.time() - t0
                print(f"  [Stride {stride}] {cls}: {i+1}/{len(rows8)} clips, elapsed {el/60:.1f} min", flush=True)
        # 리스트 순서를 Stride 8 과 완전히 동일하게 유지 (GKF 인덱스 호환)
        with open(os.path.join(LIST_DIR, f"cs2_feat_{stride}_ft{FT}_{cls}.list"), "w") as f:
            f.write("\n".join(new_lines) + "\n")
    # 리스트 정합성 검증
    for cls in ["Normal", "Bot"]:
        a = [os.path.basename(r[0]) for r in read_list(8, cls)]
        b = [os.path.basename(r[0]) for r in read_list(stride, cls)]
        assert a == b, f"List order mismatch for stride {stride} {cls}"
    print(f"  -> Stride {stride} extraction done, list order verified identical to Stride 8.")


def train_strict(stride):
    """rev_exp1_strict_protocol.run_strict_train_val_test 와 동일한 절차"""
    args = init_args()
    with open(os.path.join(BASE_DIR, "gkf_splits", "gkf_5fold_idx.pickle"), "rb") as f:
        gkf_splits = pickle.load(f)
    lr_list = eval(args['lr'])
    num_iters = len(lr_list)
    list_path = f"cs2_feat_{stride}_ft{FT}"
    normal_match_ids = get_match_ids(list_path, is_normal=True)
    bot_match_ids = get_match_ids(list_path, is_normal=False)
    CS2_dataloader.feature_cache = {}

    fold_05, fold_08, fold_opt = [], [], []
    pooled_labels, pooled_scores, pooled_names = [], [], []
    print(f"\n========== [Strict Train/Val/Test] FT={FT}, Stride={stride} ==========")
    for fold_idx in range(5):
        norm_trainval_idx = gkf_splits["Normal"][fold_idx]["train_idx"]
        norm_test_idx = gkf_splits["Normal"][fold_idx]["test_idx"]
        bot_trainval_idx = gkf_splits["Bot"][fold_idx]["train_idx"]
        bot_test_idx = gkf_splits["Bot"][fold_idx]["test_idx"]

        gss_norm = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args['seed'] + fold_idx)
        n_tr, n_val = next(gss_norm.split(norm_trainval_idx, groups=normal_match_ids[norm_trainval_idx]))
        norm_train_idx, norm_val_idx = norm_trainval_idx[n_tr], norm_trainval_idx[n_val]
        gss_bot = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args['seed'] + fold_idx)
        b_tr, b_val = next(gss_bot.split(bot_trainval_idx, groups=bot_match_ids[bot_trainval_idx]))
        bot_train_idx, bot_val_idx = bot_trainval_idx[b_tr], bot_trainval_idx[b_val]

        for ids, tr, va, te in [(normal_match_ids, norm_train_idx, norm_val_idx, norm_test_idx),
                                (bot_match_ids, bot_train_idx, bot_val_idx, bot_test_idx)]:
            assert not set(ids[tr]) & set(ids[va])
            assert not set(ids[tr]) & set(ids[te])
            assert not set(ids[va]) & set(ids[te])

        utils.set_seed(args['seed'] + fold_idx)
        worker_init_fn = np.random.seed(args['seed'] + fold_idx)
        net = WSAD(input_size=1024, flag="Train", a_nums=60, n_nums=60, frame_window=16).cuda()
        criterion = AD_Loss(frame_window=16)
        optimizer = torch.optim.Adam(net.parameters(), lr=lr_list[0], betas=(0.9, 0.999), weight_decay=0.00005)

        mk = lambda mode, seg, idx, is_n: CS2_dataloader(mode=mode, num_segments=seg, len_feature=1024, list_fname=list_path, idx_list=idx, is_normal=is_n)
        normal_train_loader = data.DataLoader(mk('Train', 1, norm_train_idx, True), batch_size=64, shuffle=True, num_workers=0, worker_init_fn=worker_init_fn, drop_last=True)
        abnormal_train_loader = data.DataLoader(mk('Train', 1, bot_train_idx, False), batch_size=64, shuffle=True, num_workers=0, worker_init_fn=worker_init_fn, drop_last=True)
        val_loader = data.DataLoader(data.ConcatDataset([mk('Test', args['num_segments'], norm_val_idx, True), mk('Test', args['num_segments'], bot_val_idx, False)]), batch_size=1, shuffle=False, num_workers=0)
        test_loader = data.DataLoader(data.ConcatDataset([mk('Test', args['num_segments'], norm_test_idx, True), mk('Test', args['num_segments'], bot_test_idx, False)]), batch_size=1, shuffle=False, num_workers=0)

        best_val_acc, best_val_f1, best_step, best_opt_thresh = -1.0, -1.0, -1, 0.5
        model_save_path = os.path.join(REV_DIR, "models_val_selected", f"cs2_feat_{stride}_ft{FT}_fold{fold_idx}.pkl")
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
                    best_val_acc, best_val_f1, best_step = vm["acc"], vm["f1"], step
                    torch.save(net.state_dict(), model_save_path)
                    best_th_f1 = -1
                    for th in np.linspace(0.1, 0.9, 81):
                        f1_th = f1_score(vl, (vs > th).astype(int), zero_division=0)
                        if f1_th > best_th_f1:
                            best_th_f1, best_opt_thresh = f1_th, th

        net.load_state_dict(torch.load(model_save_path, weights_only=True))
        tl, ts, tn = evaluate_loader(net, test_loader)
        m05 = compute_metrics(tl, ts, 0.5); m05["best_val_step"] = best_step; m05["best_val_acc"] = best_val_acc
        m08 = compute_metrics(tl, ts, 0.8)
        mopt = compute_metrics(tl, ts, best_opt_thresh); mopt["opt_thresh"] = best_opt_thresh
        fold_05.append(m05); fold_08.append(m08); fold_opt.append(mopt)
        pooled_labels.extend(tl.tolist()); pooled_scores.extend(ts.tolist()); pooled_names.extend(tn)
        print(f"  Fold {fold_idx+1} (Val step {best_step}): Acc={m05['acc']*100:.2f}%, Pre={m05['pre']*100:.2f}%, Rec={m05['rec']*100:.2f}%, F1={m05['f1']*100:.2f}%, FPR={m05['fpr']*100:.2f}%, ROC-AUC={m05['roc_auc']*100:.2f}%", flush=True)

    pooled_labels = np.array(pooled_labels); pooled_scores = np.array(pooled_scores)
    ci_05 = bootstrap_ci(pooled_labels, pooled_scores, threshold=0.5)
    print(f"--- Summary Stride {stride} ---")
    for k in ["acc", "pre", "rec", "f1", "fpr", "roc_auc", "pr_auc"]:
        vals = [m[k] * 100 for m in fold_05]
        print(f"  {k.upper():8s}: {np.mean(vals):.2f}% ± {np.std(vals):.2f}% (95% CI: [{ci_05[k][0]*100:.2f}%, {ci_05[k][1]*100:.2f}%])")
    res = {"fold_05": fold_05, "fold_08": fold_08, "fold_opt": fold_opt, "pooled_labels": pooled_labels,
           "pooled_scores": pooled_scores, "pooled_names": pooled_names, "ci_05": ci_05}
    with open(os.path.join(REV_DIR, f"exp_stride{stride}_ft{FT}_strict_results.pickle"), "wb") as f:
        pickle.dump(res, f)
    print(f"Saved exp_stride{stride}_ft{FT}_strict_results.pickle", flush=True)


if __name__ == "__main__":
    strides = [int(s) for s in sys.argv[1:]] if len(sys.argv) > 1 else [4, 2, 1]
    print("Free disk on E: (GB):", round(shutil.disk_usage(os.path.expandvars("$EXP_ROOT")).free / 1e9, 1))
    extractor = load_local_i3d(FT)
    sanity_check_reproduction(extractor)
    for s in strides:
        extract_stride(extractor, s)
        train_strict(s)
    print("ALL DONE")
