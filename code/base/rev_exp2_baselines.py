import os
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

from model import WSAD
from train import AD_Loss, train
import utils
from options import init_args
from rev_exp1_strict_protocol import CS2_dataloader, evaluate_loader, compute_metrics, bootstrap_ci, get_match_ids

BASE_DIR = os.path.expandvars(r"$EXP_ROOT")
REV_DIR = os.path.join(BASE_DIR, "revision_results")
os.makedirs(REV_DIR, exist_ok=True)

# 1. Baseline 1: MLP-MIL (Sultani et al., CVPR 2018 style 3-layer MLP with MIL ranking/BCE loss)
class BaselineMLP(nn.Module):
    def __init__(self, input_size=1024):
        super().__init__()
        self.flag = "Train"
        self.net = nn.Sequential(
            nn.Linear(input_size, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        if len(x.size()) == 4:
            b, n, t, d = x.size()
            x = x.reshape(b * n, t, d)
        else:
            b, t, d = x.size()
            n = 1
        out = self.net(x).reshape(b, n, -1).mean(1)
        return {"frame": out}

# 2. Baseline 2: Bi-LSTM MIL (Temporal recurrent baseline)
class BaselineBiLSTM(nn.Module):
    def __init__(self, input_size=1024, hidden_size=256):
        super().__init__()
        self.flag = "Train"
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=2, batch_first=True, bidirectional=True, dropout=0.5)
        self.head = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        if len(x.size()) == 4:
            b, n, t, d = x.size()
            x = x.reshape(b * n, t, d)
        else:
            b, t, d = x.size()
            n = 1
        h, _ = self.lstm(x)
        out = self.head(h).reshape(b, n, -1).mean(1)
        return {"frame": out}

# 3. Baseline 3: Transformer-Only MIL (Self-Attention without Dual Memory Units & Uncertainty Regulation)
class BaselineTransformerNoDMU(nn.Module):
    def __init__(self, input_size=1024):
        super().__init__()
        from model import Temporal, ADCLS_head
        from translayer import Transformer
        self.flag = "Train"
        self.embedding = Temporal(input_size, 512)
        self.selfatt = Transformer(512, 2, 4, 128, 512, dropout=0.5)
        self.cls_head = ADCLS_head(512, 1)

    def forward(self, x):
        if len(x.size()) == 4:
            b, n, t, d = x.size()
            x = x.reshape(b * n, t, d)
        else:
            b, t, d = x.size()
            n = 1
        x = self.embedding(x)
        x = self.selfatt(x)
        out = self.cls_head(x).reshape(b, n, -1).mean(1)
        return {"frame": out}

class StandardMILLoss(nn.Module):
    def __init__(self, frame_window=16):
        super().__init__()
        self.bce = nn.BCELoss()
        self.frame_window = frame_window

    def forward(self, result, _label):
        _label = _label.float()
        att = result["frame"]
        t = att.size(1)
        k = max(1, t // self.frame_window + 1)
        top_scores = torch.topk(att, k, dim=-1)[0].mean(-1)
        loss = self.bce(top_scores, _label)
        return loss, {"total_loss": loss}

def run_baselines():
    args = init_args()
    with open(os.path.join(BASE_DIR, "gkf_splits", "gkf_5fold_idx.pickle"), "rb") as f:
        gkf_splits = pickle.load(f)

    # Evaluate baselines on fine-tuned features (Stride=8, FT=1) and non-fine-tuned (Stride=8, FT=0)
    baseline_defs = [
        ("MLP_MIL", lambda: BaselineMLP(1024).cuda(), StandardMILLoss(16), 1500),
        ("BiLSTM_MIL", lambda: BaselineBiLSTM(1024, 256).cuda(), StandardMILLoss(16), 1500),
        ("Transformer_w_o_DMU", lambda: BaselineTransformerNoDMU(1024).cuda(), StandardMILLoss(16), 1500),
    ]

    results = {}

    for ft in [0, 1]:
        stride = 8
        list_path = f"cs2_feat_{stride}_ft{ft}"
        normal_match_ids = get_match_ids(list_path, is_normal=True)
        bot_match_ids = get_match_ids(list_path, is_normal=False)

        for b_name, model_fn, criterion, num_iters in baseline_defs:
            key = f"{b_name}_stride{stride}_ft{ft}"
            print(f"\n========== Running Baseline: {key} ==========")
            fold_metrics_05 = []
            pooled_labels, pooled_scores = [], []

            for fold_idx in range(5):
                norm_trainval_idx = gkf_splits["Normal"][fold_idx]["train_idx"]
                norm_test_idx = gkf_splits["Normal"][fold_idx]["test_idx"]
                bot_trainval_idx = gkf_splits["Bot"][fold_idx]["train_idx"]
                bot_test_idx = gkf_splits["Bot"][fold_idx]["test_idx"]

                gss_norm = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args['seed'] + fold_idx)
                n_tr_sub, n_val_sub = next(gss_norm.split(norm_trainval_idx, groups=normal_match_ids[norm_trainval_idx]))
                norm_train_idx = norm_trainval_idx[n_tr_sub]
                norm_val_idx = norm_trainval_idx[n_val_sub]

                gss_bot = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args['seed'] + fold_idx)
                b_tr_sub, b_val_sub = next(gss_bot.split(bot_trainval_idx, groups=bot_match_ids[bot_trainval_idx]))
                bot_train_idx = bot_trainval_idx[b_tr_sub]
                bot_val_idx = bot_trainval_idx[b_val_sub]

                utils.set_seed(args['seed'] + fold_idx)
                worker_init_fn = np.random.seed(args['seed'] + fold_idx)

                net = model_fn()
                optimizer = torch.optim.Adam(net.parameters(), lr=0.0001, betas=(0.9, 0.999), weight_decay=0.00005)

                # Note: For sequence models in Train mode, use num_segments=16 so temporal structure is preserved
                normal_train_loader = data.DataLoader(
                    CS2_dataloader(mode='Train', num_segments=16, len_feature=1024, list_fname=list_path, idx_list=norm_train_idx, is_normal=True),
                    batch_size=64, shuffle=True, num_workers=0, worker_init_fn=worker_init_fn, drop_last=True)
                abnormal_train_loader = data.DataLoader(
                    CS2_dataloader(mode='Train', num_segments=16, len_feature=1024, list_fname=list_path, idx_list=bot_train_idx, is_normal=False),
                    batch_size=64, shuffle=True, num_workers=0, worker_init_fn=worker_init_fn, drop_last=True)

                val_dataset = data.ConcatDataset([
                    CS2_dataloader(mode='Test', num_segments=32, len_feature=1024, list_fname=list_path, idx_list=norm_val_idx, is_normal=True),
                    CS2_dataloader(mode='Test', num_segments=32, len_feature=1024, list_fname=list_path, idx_list=bot_val_idx, is_normal=False)
                ])
                val_loader = data.DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)

                test_dataset = data.ConcatDataset([
                    CS2_dataloader(mode='Test', num_segments=32, len_feature=1024, list_fname=list_path, idx_list=norm_test_idx, is_normal=True),
                    CS2_dataloader(mode='Test', num_segments=32, len_feature=1024, list_fname=list_path, idx_list=bot_test_idx, is_normal=False)
                ])
                test_loader = data.DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)

                best_val_acc = -1.0
                best_val_f1 = -1.0
                best_state = None

                for step in range(1, num_iters + 1):
                    if (step - 1) % len(normal_train_loader) == 0:
                        normal_loader_iter = iter(normal_train_loader)
                    if (step - 1) % len(abnormal_train_loader) == 0:
                        abnormal_loader_iter = iter(abnormal_train_loader)
                    train(net, normal_loader_iter, abnormal_loader_iter, optimizer, criterion, step)

                    if step % 50 == 0 and step > 5:
                        val_labels, val_scores, _ = evaluate_loader(net, val_loader)
                        val_m = compute_metrics(val_labels, val_scores, threshold=0.5)
                        if (val_m["acc"] > best_val_acc) or (val_m["acc"] == best_val_acc and val_m["f1"] > best_val_f1):
                            best_val_acc = val_m["acc"]
                            best_val_f1 = val_m["f1"]
                            best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}

                net.load_state_dict({k: v.cuda() for k, v in best_state.items()})
                test_labels, test_scores, _ = evaluate_loader(net, test_loader)
                m_05 = compute_metrics(test_labels, test_scores, threshold=0.5)
                fold_metrics_05.append(m_05)
                pooled_labels.extend(test_labels.tolist())
                pooled_scores.extend(test_scores.tolist())

            pooled_labels = np.array(pooled_labels)
            pooled_scores = np.array(pooled_scores)
            ci_05 = bootstrap_ci(pooled_labels, pooled_scores, threshold=0.5)

            results[key] = {
                "fold_05": fold_metrics_05,
                "ci_05": ci_05
            }
            print(f"Summary {key}: Acc={np.mean([m['acc']*100 for m in fold_metrics_05]):.2f}%, Pre={np.mean([m['pre']*100 for m in fold_metrics_05]):.2f}%, Rec={np.mean([m['rec']*100 for m in fold_metrics_05]):.2f}%, F1={np.mean([m['f1']*100 for m in fold_metrics_05]):.2f}%, ROC-AUC={np.mean([m['roc_auc']*100 for m in fold_metrics_05]):.2f}%")

    with open(os.path.join(REV_DIR, "exp2_baselines_results.pickle"), "wb") as f:
        pickle.dump(results, f)
    print("\nSaved baseline comparison results to revision_results/exp2_baselines_results.pickle")

if __name__ == "__main__":
    run_baselines()
