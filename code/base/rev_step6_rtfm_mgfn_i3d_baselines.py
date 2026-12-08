"""
Phase 1 - Step 6: Missing Comparisons Requested by R1, R6, and Prof. Dr. Oh:
  1. Standalone Fine-tuned I3D Classifier (NO UR-DMU / MIL head):
     - Variant A: Uniform 16 frames per clip (exact training input format of i3d_finetuning.py)
     - Variant B: Sliding-window Stride=8 max-pooling across every 16-frame window (exact UR-DMU window input)
  2. RTFM (Tian et al., ICCV 2021 - Robust Temporal Feature Magnitude Learning)
  3. MGFN (Chen et al., AAAI 2023 - Magnitude-Contrastive Glance-and-Focus Network)

All evaluated under identical Strict Train / Val / Test 5-Fold protocol (3,000 steps, Val checkpoint selection).
NOTE: Requires GPU - run AFTER rev_step4_extract_and_train_strides.py finishes.
"""
import os
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data
from sklearn.model_selection import GroupShuffleSplit

from train import train
import utils
from options import init_args
from feature_extraction_v2 import load_video_frames, split_clips
from rev_exp1_strict_protocol import CS2_dataloader, evaluate_loader, compute_metrics, bootstrap_ci, get_match_ids

BASE_DIR = os.path.expandvars(r"$EXP_ROOT")
RAW_DIR = os.path.expandvars(r"$REPO_ROOT\raw_data\Preprocessed_match_data")
REV_DIR = os.path.join(BASE_DIR, "revision_results")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# 1. Standalone Fine-tuned I3D Classifier (Zero leakage: trained only on 001..010)
# ==============================================================================
def evaluate_standalone_i3d():
    local_hub = os.path.expandvars(r"$TORCH_HUB_DIR")
    i3d = torch.hub.load(local_hub, 'i3d_r50', source='local', pretrained=False)
    i3d.blocks[-1].proj = nn.Linear(i3d.blocks[-1].proj.in_features, 2)
    i3d.load_state_dict(torch.load(os.path.join(BASE_DIR, "best_i3d_model_v4.pth"), map_location='cpu', weights_only=True))
    i3d = i3d.to(device).eval()

    with open(os.path.join(BASE_DIR, "gkf_splits", "gkf_5fold_idx.pickle"), "rb") as f:
        gkf_splits = pickle.load(f)

    def read_list_paths(is_normal):
        cls_s = "Normal" if is_normal else "Bot"
        with open(os.path.join(BASE_DIR, "list", f"cs2_feat_8_ft1_{cls_s}.list"), "r") as f:
            return [line.strip().split()[0] for line in f if line.strip()]

    norm_npys = read_list_paths(True)
    bot_npys = read_list_paths(False)

    def npy_to_mp4(p):
        name = os.path.basename(p).replace(".npy", "")
        mid = name.split("-")[0]
        cdir = "Normal_match" if name.startswith("Normal") else "Bot_match"
        return os.path.join(RAW_DIR, cdir, mid, name + ".mp4")

    # Compute scores once per clip across all 3,580 CV clips in exact fold order
    clip_scores_uniform = {}
    clip_scores_stride8_max = {}

    all_items = [(npy_to_mp4(p), 0, os.path.basename(p).replace(".npy", "")) for p in norm_npys] + \
                [(npy_to_mp4(p), 1, os.path.basename(p).replace(".npy", "")) for p in bot_npys]

    print(f"\n========== Running Standalone Fine-tuned I3D on {len(all_items)} Unseen CV Clips ==========")
    for idx, (mp4_path, lbl, cname) in enumerate(all_items):
        frames = load_video_frames(mp4_path)
        n_f = len(frames)

        # Variant A: Uniform 16 frames (exact match to i3d_finetuning.py read_video)
        step = max(1, n_f // 16)
        u_frames = [frames[i] for i in range(0, n_f, step)][:16]
        while len(u_frames) < 16:
            u_frames.append(np.zeros((224, 224, 3), dtype=np.uint8))
        u_np = np.stack(u_frames).astype(np.float32) / 255.0
        u_t = torch.from_numpy(u_np.transpose(3, 0, 1, 2)).unsqueeze(0).to(device)
        with torch.no_grad():
            prob_u = float(torch.softmax(i3d(u_t), dim=-1)[0, 1].item())
        clip_scores_uniform[cname] = prob_u

        # Variant B: Sliding windows (clip_len=16, stride=8), batched on GPU, take max prob
        windows = split_clips(frames, clip_len=16, stride=8, pad_last=True)
        w_probs = []
        for b0 in range(0, len(windows), 32):
            batch = np.stack([np.stack(w).astype(np.float32) / 255.0 for w in windows[b0:b0 + 32]])
            batch_t = torch.from_numpy(batch.transpose(0, 4, 1, 2, 3)).to(device)
            with torch.no_grad():
                p_b = torch.softmax(i3d(batch_t), dim=-1)[:, 1].cpu().numpy()
            w_probs.extend(p_b.tolist())
        clip_scores_stride8_max[cname] = float(max(w_probs)) if w_probs else prob_u

        if (idx + 1) % 300 == 0:
            print(f"  Evaluated {idx+1}/{len(all_items)} clips...", flush=True)

    # Aggregate using exact 5-fold splits matching exp1
    out = {}
    for variant_tag, score_map in [("I3D_Standalone_Uniform16", clip_scores_uniform),
                                   ("I3D_Standalone_Stride8_Max", clip_scores_stride8_max)]:
        fold_05, fold_08 = [], []
        pooled_labels, pooled_scores = [], []
        for fold_idx in range(5):
            n_te = gkf_splits["Normal"][fold_idx]["test_idx"]
            b_te = gkf_splits["Bot"][fold_idx]["test_idx"]
            names_fold = [os.path.basename(norm_npys[i]).replace(".npy", "") for i in n_te] + \
                         [os.path.basename(bot_npys[i]).replace(".npy", "") for i in b_te]
            y_fold = np.array([0] * len(n_te) + [1] * len(b_te))
            s_fold = np.array([score_map[nm] for nm in names_fold])
            fold_05.append(compute_metrics(y_fold, s_fold, threshold=0.5))
            fold_08.append(compute_metrics(y_fold, s_fold, threshold=0.8))
            pooled_labels.extend(y_fold.tolist())
            pooled_scores.extend(s_fold.tolist())
        pooled_labels = np.array(pooled_labels)
        pooled_scores = np.array(pooled_scores)
        out[variant_tag] = {
            "fold_05": fold_05,
            "fold_08": fold_08,
            "pooled_labels": pooled_labels,
            "pooled_scores": pooled_scores,
            "ci_05": bootstrap_ci(pooled_labels, pooled_scores, threshold=0.5)
        }
        print(f"Summary [{variant_tag} @0.5]: Acc={np.mean([m['acc']*100 for m in fold_05]):.2f}±{np.std([m['acc']*100 for m in fold_05]):.2f}%, Pre={np.mean([m['pre']*100 for m in fold_05]):.2f}%, Rec={np.mean([m['rec']*100 for m in fold_05]):.2f}%, F1={np.mean([m['f1']*100 for m in fold_05]):.2f}%, FPR={np.mean([m['fpr']*100 for m in fold_05]):.2f}%, ROC={np.mean([m['roc_auc']*100 for m in fold_05]):.2f}%")
    return out


# ==============================================================================
# 2. RTFM (Tian et al., ICCV 2021) for I3D features
# ==============================================================================
class _NonLocalBlock1D(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.inter = dim // 2
        self.g = nn.Conv1d(dim, self.inter, 1)
        self.theta = nn.Conv1d(dim, self.inter, 1)
        self.phi = nn.Conv1d(dim, self.inter, 1)
        self.W = nn.Sequential(nn.Conv1d(self.inter, dim, 1), nn.BatchNorm1d(dim))
        nn.init.constant_(self.W[1].weight, 0)
        nn.init.constant_(self.W[1].bias, 0)

    def forward(self, x):  # (B, C, T)
        b = x.size(0)
        g_x = self.g(x).view(b, self.inter, -1).permute(0, 2, 1)
        theta_x = self.theta(x).view(b, self.inter, -1).permute(0, 2, 1)
        phi_x = self.phi(x).view(b, self.inter, -1)
        f = torch.matmul(theta_x, phi_x)
        f_div = F.softmax(f / (self.inter ** 0.5), dim=-1)
        y = torch.matmul(f_div, g_x).permute(0, 2, 1).contiguous().view(b, self.inter, -1)
        return x + self.W(y)


class RTFMNet(nn.Module):
    def __init__(self, input_size=1024, hidden_dim=512):
        super().__init__()
        self.flag = "Train"
        self.proj = nn.Conv1d(input_size, hidden_dim, kernel_size=3, padding=1)
        self.conv_1 = nn.Sequential(nn.Conv1d(hidden_dim, 128, 3, padding=1, dilation=1), nn.ReLU(), nn.BatchNorm1d(128))
        self.conv_2 = nn.Sequential(nn.Conv1d(hidden_dim, 128, 3, padding=2, dilation=2), nn.ReLU(), nn.BatchNorm1d(128))
        self.conv_3 = nn.Sequential(nn.Conv1d(hidden_dim, 128, 3, padding=4, dilation=4), nn.ReLU(), nn.BatchNorm1d(128))
        self.conv_4 = nn.Sequential(nn.Conv1d(hidden_dim, 128, 1), nn.ReLU(), nn.BatchNorm1d(128))
        self.non_local = _NonLocalBlock1D(hidden_dim)
        self.conv_5 = nn.Sequential(nn.Conv1d(hidden_dim * 2, hidden_dim, 3, padding=1), nn.ReLU(), nn.Dropout(0.5))
        self.cls_head = nn.Sequential(
            nn.Linear(hidden_dim, 128), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, 1), nn.Sigmoid()
        )

    def forward(self, x):
        if len(x.size()) == 4:
            b, n, t, d = x.size()
            x = x.reshape(b * n, t, d)
        else:
            b, t, d = x.size()
            n = 1
        xt = F.relu(self.proj(x.permute(0, 2, 1)))  # (B, 512, T)
        pdc = torch.cat([self.conv_1(xt), self.conv_2(xt), self.conv_3(xt), self.conv_4(xt)], dim=1)
        nl = self.non_local(xt)
        feat = self.conv_5(torch.cat([pdc, nl], dim=1)).permute(0, 2, 1)  # (B, T, 512)
        mag = torch.norm(feat, p=2, dim=-1)  # (B, T)
        scores = self.cls_head(feat).squeeze(-1).reshape(b, n, t).mean(1)  # (B, T)
        return {"frame": scores, "mag": mag.reshape(b, n, t).mean(1)}


class RTFMLoss(nn.Module):
    def __init__(self, k_div=16, margin=100.0):
        super().__init__()
        self.bce = nn.BCELoss()
        self.k_div = k_div
        self.margin = margin

    def forward(self, result, _label):
        _label = _label.float()
        scores = result["frame"]
        mag = result["mag"]
        b = _label.size(0) // 2
        t = scores.size(1)
        k = max(1, t // self.k_div + 1)

        n_scores, a_scores = scores[:b], scores[b:]
        n_mag, a_mag = mag[:b], mag[b:]

        # Select top-k snippet features by magnitude (RTFM core idea)
        _, n_idx = torch.topk(n_mag, k, dim=-1)
        _, a_idx = torch.topk(a_mag, k, dim=-1)

        n_top_s = torch.gather(n_scores, 1, n_idx).mean(-1)
        a_top_s = torch.gather(a_scores, 1, a_idx).mean(-1)
        cls_loss = self.bce(torch.cat([n_top_s, a_top_s], dim=0), _label)

        n_top_m = torch.gather(n_mag, 1, n_idx).mean(-1)
        a_top_m = torch.gather(a_mag, 1, a_idx).mean(-1)
        # RTFM feature magnitude loss
        mag_loss = 0.0001 * (torch.abs(self.margin - a_top_m).mean() + torch.norm(n_top_m, p=2) / max(1, b))
        smooth = 8e-5 * torch.mean((a_scores[:, 1:] - a_scores[:, :-1]) ** 2) if t > 1 else 0.0
        sparsity = 8e-5 * torch.mean(a_scores)
        total = cls_loss + mag_loss + smooth + sparsity
        return total, {"total_loss": total}


# ==============================================================================
# 3. MGFN (Chen et al., AAAI 2023) for I3D features
# ==============================================================================
class MGFNNet(nn.Module):
    def __init__(self, input_size=1024, dim=512):
        super().__init__()
        self.flag = "Train"
        self.to_emb = nn.Sequential(nn.Linear(input_size + 1, dim), nn.GELU())
        # Glance (Global Self-Attention)
        enc_layer = nn.TransformerEncoderLayer(d_model=dim, nhead=4, dim_feedforward=dim * 2, dropout=0.3, batch_first=True, activation="gelu")
        self.glance = nn.TransformerEncoder(enc_layer, num_layers=2)
        # Focus (Local Temporal Depthwise-Separable Conv)
        self.focus = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=4),
            nn.GELU(),
            nn.Conv1d(dim, dim, kernel_size=3, padding=1),
            nn.GELU()
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Dropout(0.3), nn.Linear(128, 1), nn.Sigmoid())

    def forward(self, x):
        if len(x.size()) == 4:
            b, n, t, d = x.size()
            x = x.reshape(b * n, t, d)
        else:
            b, t, d = x.size()
            n = 1
        # Feature Amplification Mechanism (FAM): concatenate L2 magnitude feature
        raw_mag = torch.norm(x, p=2, dim=-1, keepdim=True)
        raw_mag_norm = raw_mag / (raw_mag.max(dim=1, keepdim=True)[0] + 1e-6)
        x_in = self.to_emb(torch.cat([x, raw_mag_norm], dim=-1))  # (B, T, dim)
        g = self.glance(x_in)
        f = self.focus(x_in.permute(0, 2, 1)).permute(0, 2, 1)
        feat = self.norm(x_in + g + f)
        scores = self.head(feat).squeeze(-1).reshape(b, n, t).mean(1)
        return {"frame": scores, "feat": feat.reshape(b, n, t, -1).mean(1)}


class MGFNLoss(nn.Module):
    def __init__(self, k_div=16):
        super().__init__()
        self.bce = nn.BCELoss()
        self.k_div = k_div

    def forward(self, result, _label):
        _label = _label.float()
        scores = result["frame"]
        feat = result["feat"]
        b = _label.size(0) // 2
        t = scores.size(1)
        k = max(1, t // self.k_div + 1)

        top_s, top_idx = torch.topk(scores, k, dim=-1)
        cls_loss = self.bce(top_s.mean(-1), _label)

        # Magnitude-Contrastive regularization between top-k normal vs abnormal embeddings
        top_feat = torch.gather(feat, 1, top_idx.unsqueeze(-1).expand(-1, -1, feat.size(-1))).mean(1)
        n_f = F.normalize(top_feat[:b], dim=-1)
        a_f = F.normalize(top_feat[b:], dim=-1)
        # Cosine similarity: encourage intra-class compactness and inter-class separation
        pos_sim = torch.matmul(n_f, n_f.t()).mean()
        neg_sim = torch.matmul(n_f, a_f.t()).mean()
        mc_loss = 0.05 * torch.relu(neg_sim - pos_sim + 0.5)
        return cls_loss + mc_loss, {"total_loss": cls_loss + mc_loss}


def run_ws_vad_baselines():
    args = init_args()
    lr_list = eval(args['lr'])
    num_iters = len(lr_list)  # 3000 steps

    with open(os.path.join(BASE_DIR, "gkf_splits", "gkf_5fold_idx.pickle"), "rb") as f:
        gkf_splits = pickle.load(f)

    models_cfg = [
        ("RTFM_seg16", 16, lambda: RTFMNet(1024).to(device), RTFMLoss(16)),
        ("MGFN_seg16", 16, lambda: MGFNNet(1024).to(device), MGFNLoss(16)),
    ]

    results = {}
    stride = 8
    for ft in [0, 1]:
        list_path = f"cs2_feat_{stride}_ft{ft}"
        normal_match_ids = get_match_ids(list_path, is_normal=True)
        bot_match_ids = get_match_ids(list_path, is_normal=False)
        CS2_dataloader.feature_cache = {}

        for mname, train_seg, model_fn, criterion in models_cfg:
            key = f"{mname}_stride{stride}_ft{ft}"
            print(f"\n========== Running {key} (Strict Train/Val/Test, {num_iters} steps) ==========")
            fold_05, fold_08 = [], []
            pooled_labels, pooled_scores = [], []

            for fold_idx in range(5):
                norm_trainval_idx = gkf_splits["Normal"][fold_idx]["train_idx"]
                norm_test_idx = gkf_splits["Normal"][fold_idx]["test_idx"]
                bot_trainval_idx = gkf_splits["Bot"][fold_idx]["train_idx"]
                bot_test_idx = gkf_splits["Bot"][fold_idx]["test_idx"]

                gss_n = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args['seed'] + fold_idx)
                ntr, nval = next(gss_n.split(norm_trainval_idx, groups=normal_match_ids[norm_trainval_idx]))
                norm_train_idx, norm_val_idx = norm_trainval_idx[ntr], norm_trainval_idx[nval]

                gss_b = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args['seed'] + fold_idx)
                btr, bval = next(gss_b.split(bot_trainval_idx, groups=bot_match_ids[bot_trainval_idx]))
                bot_train_idx, bot_val_idx = bot_trainval_idx[btr], bot_trainval_idx[bval]

                utils.set_seed(args['seed'] + fold_idx)
                worker_init_fn = np.random.seed(args['seed'] + fold_idx)
                net = model_fn()
                optimizer = torch.optim.Adam(net.parameters(), lr=lr_list[0], betas=(0.9, 0.999), weight_decay=0.00005)

                mk = lambda mode, seg, idx, is_n: CS2_dataloader(mode=mode, num_segments=seg, len_feature=1024, list_fname=list_path, idx_list=idx, is_normal=is_n)
                normal_train_loader = data.DataLoader(mk('Train', train_seg, norm_train_idx, True), batch_size=64, shuffle=True, num_workers=0, worker_init_fn=worker_init_fn, drop_last=True)
                abnormal_train_loader = data.DataLoader(mk('Train', train_seg, bot_train_idx, False), batch_size=64, shuffle=True, num_workers=0, worker_init_fn=worker_init_fn, drop_last=True)
                val_loader = data.DataLoader(data.ConcatDataset([mk('Test', args['num_segments'], norm_val_idx, True), mk('Test', args['num_segments'], bot_val_idx, False)]), batch_size=1, shuffle=False, num_workers=0)
                test_loader = data.DataLoader(data.ConcatDataset([mk('Test', args['num_segments'], norm_test_idx, True), mk('Test', args['num_segments'], bot_test_idx, False)]), batch_size=1, shuffle=False, num_workers=0)

                best_val_acc, best_val_f1, best_state = -1.0, -1.0, None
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
                            best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}

                net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
                torch.save(best_state, os.path.join(REV_DIR, "models_val_selected", f"baseline_{key}_fold{fold_idx}.pkl"))
                tl, ts, _ = evaluate_loader(net, test_loader)
                fold_05.append(compute_metrics(tl, ts, threshold=0.5))
                fold_08.append(compute_metrics(tl, ts, threshold=0.8))
                pooled_labels.extend(tl.tolist())
                pooled_scores.extend(ts.tolist())

            pooled_labels = np.array(pooled_labels)
            pooled_scores = np.array(pooled_scores)
            results[key] = {
                "fold_05": fold_05,
                "fold_08": fold_08,
                "pooled_labels": pooled_labels,
                "pooled_scores": pooled_scores,
                "ci_05": bootstrap_ci(pooled_labels, pooled_scores, threshold=0.5)
            }
            print(f"Summary [{key} @0.5]: Acc={np.mean([m['acc']*100 for m in fold_05]):.2f}±{np.std([m['acc']*100 for m in fold_05]):.2f}%, Pre={np.mean([m['pre']*100 for m in fold_05]):.2f}%, Rec={np.mean([m['rec']*100 for m in fold_05]):.2f}%, F1={np.mean([m['f1']*100 for m in fold_05]):.2f}%, FPR={np.mean([m['fpr']*100 for m in fold_05]):.2f}%, ROC={np.mean([m['roc_auc']*100 for m in fold_05]):.2f}%")

    return results


if __name__ == "__main__":
    i3d_res = evaluate_standalone_i3d()
    ws_res = run_ws_vad_baselines()
    merged = {**i3d_res, **ws_res}
    out_p = os.path.join(REV_DIR, "exp6_rtfm_mgfn_i3d_results.pickle")
    with open(out_p, "wb") as f:
        pickle.dump(merged, f)
    print("\nSaved", out_p)
