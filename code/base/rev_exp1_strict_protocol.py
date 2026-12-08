import os
import time
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as data
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    roc_auc_score, average_precision_score, confusion_matrix
)
from sklearn.model_selection import GroupShuffleSplit
from tqdm import tqdm

from model import WSAD
from train import AD_Loss, train
import utils
from options import init_args

BASE_DIR = os.path.expandvars(r"$EXP_ROOT")
REV_DIR = os.path.join(BASE_DIR, "revision_results")
os.makedirs(REV_DIR, exist_ok=True)
os.makedirs(os.path.join(REV_DIR, "models_val_selected"), exist_ok=True)

class CS2_dataloader(data.Dataset):
    feature_cache = {}

    def __init__(self, mode, num_segments, len_feature, list_fname, idx_list=None, seed=-1, is_normal=None):
        if seed >= 0:
            utils.set_seed(seed)
        self.mode = mode
        self.num_segments = num_segments
        self.len_feature = len_feature

        data_path = os.path.join(BASE_DIR, 'list', '{}_{}.list'.format(list_fname, 'Normal' if is_normal else 'Bot'))
        with open(data_path, 'r') as f:
            full_list = [line.strip().split() for line in f]
            
        if idx_list is not None:
            self.vid_list = [full_list[i] for i in idx_list]
        else:
            self.vid_list = full_list

        for vid_info in self.vid_list:
            path = vid_info[0]
            if path not in CS2_dataloader.feature_cache:
                CS2_dataloader.feature_cache[path] = np.load(path).astype(np.float32)

    def __len__(self):
        return len(self.vid_list)

    def __getitem__(self, index):
        vid_info = self.vid_list[index][0]
        name = os.path.basename(vid_info).split(".npy")[0]
        video_feature = CS2_dataloader.feature_cache[vid_info]
        label = 0 if "Normal" in vid_info else 1
        
        if self.mode == "Train":
            new_feat = np.zeros((self.num_segments, video_feature.shape[1])).astype(np.float32)
            r = np.linspace(0, len(video_feature), self.num_segments + 1, dtype=int)
            for i in range(self.num_segments):
                if r[i] != r[i+1]:
                    new_feat[i,:] = np.mean(video_feature[r[i]:r[i+1],:], 0)
                else:
                    new_feat[i:i+1,:] = video_feature[r[i]:r[i]+1,:]
            video_feature = new_feat
            return video_feature, label
        else:
            return video_feature, label, name

def evaluate_loader(net, loader):
    net.eval()
    net.flag = "Test"
    labels = []
    max_scores = []
    names = []
    with torch.no_grad():
        for _data, _label, _name in loader:
            _data = _data.cuda()
            res = net(_data)
            a_predict = res["frame"].mean(0).cpu().numpy()
            labels.append(int(_label))
            max_scores.append(float(a_predict.max()))
            names.append(_name[0])
    labels = np.array(labels)
    max_scores = np.array(max_scores)
    return labels, max_scores, names

def compute_metrics(labels, scores, threshold=0.5):
    preds = (scores > threshold).astype(int)
    acc = accuracy_score(labels, preds)
    pre = precision_score(labels, preds, zero_division=0)
    rec = recall_score(labels, preds, zero_division=0)
    f1 = f1_score(labels, preds, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    roc_auc = roc_auc_score(labels, scores)
    pr_auc = average_precision_score(labels, scores)
    return {
        "acc": acc, "pre": pre, "rec": rec, "f1": f1,
        "fpr": fpr, "fnr": fnr, "roc_auc": roc_auc, "pr_auc": pr_auc,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
    }

def bootstrap_ci(labels, scores, threshold=0.5, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(labels)
    metrics_list = {"acc": [], "pre": [], "rec": [], "f1": [], "roc_auc": [], "pr_auc": [], "fpr": []}
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        if len(np.unique(labels[idx])) < 2:
            continue
        m = compute_metrics(labels[idx], scores[idx], threshold)
        for k in metrics_list:
            metrics_list[k].append(m[k])
    ci = {}
    for k, vals in metrics_list.items():
        ci[k] = (np.percentile(vals, 2.5), np.percentile(vals, 97.5))
    return ci

def get_match_ids(list_fname, is_normal):
    data_path = os.path.join(BASE_DIR, 'list', '{}_{}.list'.format(list_fname, 'Normal' if is_normal else 'Bot'))
    with open(data_path, 'r') as f:
        paths = [line.strip().split()[0] for line in f]
    match_ids = np.array([os.path.basename(p).split('-')[0] for p in paths])
    return match_ids

def run_strict_train_val_test():
    args = init_args()
    with open(os.path.join(BASE_DIR, "gkf_splits", "gkf_5fold_idx.pickle"), "rb") as f:
        gkf_splits = pickle.load(f)

    lr_list = eval(args['lr'])
    num_iters = len(lr_list)

    all_results = {}

    for ft in [0, 1]:
        for stride in [8, 16]:
            config_key = f"stride{stride}_ft{ft}"
            print(f"\n========== [Strict Train/Val/Test] FT={ft}, Stride={stride} ==========")
            list_path = f"cs2_feat_{stride}_ft{ft}"
            
            normal_match_ids = get_match_ids(list_path, is_normal=True)
            bot_match_ids = get_match_ids(list_path, is_normal=False)

            fold_metrics_05 = []
            fold_metrics_08 = []
            fold_metrics_opt = []
            pooled_labels = []
            pooled_scores = []

            for fold_idx in range(5):
                # Outer split: 4 folds train_val, 1 fold held-out test
                norm_trainval_idx = gkf_splits["Normal"][fold_idx]["train_idx"]
                norm_test_idx = gkf_splits["Normal"][fold_idx]["test_idx"]
                bot_trainval_idx = gkf_splits["Bot"][fold_idx]["train_idx"]
                bot_test_idx = gkf_splits["Bot"][fold_idx]["test_idx"]

                # Inner split: Match-level GroupShuffleSplit (80% train, 20% val within the 4 folds)
                gss_norm = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args['seed'] + fold_idx)
                n_tr_sub, n_val_sub = next(gss_norm.split(norm_trainval_idx, groups=normal_match_ids[norm_trainval_idx]))
                norm_train_idx = norm_trainval_idx[n_tr_sub]
                norm_val_idx = norm_trainval_idx[n_val_sub]

                gss_bot = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args['seed'] + fold_idx)
                b_tr_sub, b_val_sub = next(gss_bot.split(bot_trainval_idx, groups=bot_match_ids[bot_trainval_idx]))
                bot_train_idx = bot_trainval_idx[b_tr_sub]
                bot_val_idx = bot_trainval_idx[b_val_sub]

                # Verify zero match overlap between Train, Val, Test
                assert len(set(normal_match_ids[norm_train_idx]).intersection(set(normal_match_ids[norm_val_idx]))) == 0
                assert len(set(normal_match_ids[norm_train_idx]).intersection(set(normal_match_ids[norm_test_idx]))) == 0
                assert len(set(normal_match_ids[norm_val_idx]).intersection(set(normal_match_ids[norm_test_idx]))) == 0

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

                val_dataset = data.ConcatDataset([
                    CS2_dataloader(mode='Test', num_segments=args['num_segments'], len_feature=1024, list_fname=list_path, idx_list=norm_val_idx, is_normal=True),
                    CS2_dataloader(mode='Test', num_segments=args['num_segments'], len_feature=1024, list_fname=list_path, idx_list=bot_val_idx, is_normal=False)
                ])
                val_loader = data.DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)

                test_dataset = data.ConcatDataset([
                    CS2_dataloader(mode='Test', num_segments=args['num_segments'], len_feature=1024, list_fname=list_path, idx_list=norm_test_idx, is_normal=True),
                    CS2_dataloader(mode='Test', num_segments=args['num_segments'], len_feature=1024, list_fname=list_path, idx_list=bot_test_idx, is_normal=False)
                ])
                test_loader = data.DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)

                best_val_acc = -1.0
                best_val_f1 = -1.0
                best_step = -1
                best_opt_thresh = 0.5
                model_save_path = os.path.join(REV_DIR, "models_val_selected", f"cs2_feat_{stride}_ft{ft}_fold{fold_idx}.pkl")

                for step in range(1, num_iters + 1):
                    if (step - 1) % len(normal_train_loader) == 0:
                        normal_loader_iter = iter(normal_train_loader)
                    if (step - 1) % len(abnormal_train_loader) == 0:
                        abnormal_loader_iter = iter(abnormal_train_loader)
                        
                    train(net, normal_loader_iter, abnormal_loader_iter, optimizer, criterion, step)
                    
                    if step % 50 == 0 and step > 5:
                        val_labels, val_scores, _ = evaluate_loader(net, val_loader)
                        val_m = compute_metrics(val_labels, val_scores, threshold=0.5)
                        # Select best model strictly based on Validation accuracy (tie-break with F1 and ROC-AUC)
                        if (val_m["acc"] > best_val_acc) or (val_m["acc"] == best_val_acc and val_m["f1"] > best_val_f1):
                            best_val_acc = val_m["acc"]
                            best_val_f1 = val_m["f1"]
                            best_step = step
                            torch.save(net.state_dict(), model_save_path)
                            
                            # Also find optimal threshold on validation set
                            best_th_f1 = -1
                            for th in np.linspace(0.1, 0.9, 81):
                                f1_th = f1_score(val_labels, (val_scores > th).astype(int), zero_division=0)
                                if f1_th > best_th_f1:
                                    best_th_f1 = f1_th
                                    best_opt_thresh = th

                # Now evaluate ONCE on the held-out Test fold using the validation-selected checkpoint!
                net.load_state_dict(torch.load(model_save_path))
                test_labels, test_scores, test_names = evaluate_loader(net, test_loader)
                
                m_05 = compute_metrics(test_labels, test_scores, threshold=0.5)
                m_08 = compute_metrics(test_labels, test_scores, threshold=0.8)
                m_opt = compute_metrics(test_labels, test_scores, threshold=best_opt_thresh)
                m_opt["opt_thresh"] = best_opt_thresh
                m_05["best_val_step"] = best_step
                m_05["best_val_acc"] = best_val_acc

                fold_metrics_05.append(m_05)
                fold_metrics_08.append(m_08)
                fold_metrics_opt.append(m_opt)
                pooled_labels.extend(test_labels.tolist())
                pooled_scores.extend(test_scores.tolist())

                print(f"Fold {fold_idx+1} (Val step {best_step}, Val Acc {best_val_acc*100:.2f}%) -> Test(0.5): Acc={m_05['acc']*100:.2f}%, Pre={m_05['pre']*100:.2f}%, Rec={m_05['rec']*100:.2f}%, F1={m_05['f1']*100:.2f}%, FPR={m_05['fpr']*100:.2f}%")

            pooled_labels = np.array(pooled_labels)
            pooled_scores = np.array(pooled_scores)
            ci_05 = bootstrap_ci(pooled_labels, pooled_scores, threshold=0.5)

            all_results[config_key] = {
                "fold_05": fold_metrics_05,
                "fold_08": fold_metrics_08,
                "fold_opt": fold_metrics_opt,
                "pooled_labels": pooled_labels,
                "pooled_scores": pooled_scores,
                "ci_05": ci_05
            }

            print(f"--- Summary {config_key} (Held-out Test @ 0.5) ---")
            for k in ["acc", "pre", "rec", "f1", "fpr", "roc_auc", "pr_auc"]:
                vals = [m[k]*100 for m in fold_metrics_05]
                ci_low, ci_high = ci_05[k][0]*100, ci_05[k][1]*100
                print(f"  {k.upper():8s}: {np.mean(vals):.2f}% ± {np.std(vals):.2f}% (95% Bootstrap CI: [{ci_low:.2f}%, {ci_high:.2f}%])")

            print(f"--- Summary {config_key} (Held-out Test @ 0.8) ---")
            for k in ["acc", "pre", "rec", "f1", "fpr"]:
                vals = [m[k]*100 for m in fold_metrics_08]
                print(f"  {k.upper():8s}: {np.mean(vals):.2f}% ± {np.std(vals):.2f}%")

    with open(os.path.join(REV_DIR, "exp1_strict_val_test_results.pickle"), "wb") as f:
        pickle.dump(all_results, f)
    print("\nSaved strict Train/Val/Test results to revision_results/exp1_strict_val_test_results.pickle")

if __name__ == "__main__":
    run_strict_train_val_test()
