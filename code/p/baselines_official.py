"""Official WS-VAD baselines, vendored from the authors' repositories with MINIMAL, listed changes.

Sources (third_party/, shallow clones 2026-11-26):
  RTFM    tianyu0207/RTFM               @ cf938f4c38c908ba19936ecfc60d54de7da0d8b9  (model.py, train.py)
  MGFN    carolchenyx/MGFN.             @ 98e9389e7f7f52aad401c81457fc286653de9990  (models/mgfn.py, utils/utils.py, train.py, option.py)
  Sultani WaqasSultani/AnomalyDetectionCVPR2018 @ 8aa957cdaa7eac821e07115fe63920c3b07da59d (TrainingAnomalyDetector_public.py, Keras)

Changes vs. official code (everything else is verbatim):
  [C1] feature dim is a parameter instead of hard-coded 2048 (RTFM Aggregate conv_4 in / conv_5 out / BN; MGFN channel split).
       With n_features=2048 the modules are identical to the official ones (checked by selftest()).
  [C2] crop-count bug: official slices features[0:batch_size*10] (10-crop assumption); here batch_size*ncrops.
       Identical for ncrops=10; required for our single-crop features.
  [C3] top-k guard k=min(k, T) at inference for sequences shorter than k (official would crash).
  [C4] no import-time side effects (MGFN parses argv / sets CUDA_VISIBLE_DEVICES / default cuda tensors at import);
       MGFN hyper-parameters are the option.py defaults passed explicitly. Empty-tensor accumulators are created on the
       input device (official relies on torch.set_default_tensor_type('torch.cuda.FloatTensor')).
  [C5] Sultani: Keras/Theano -> PyTorch. Architecture (512-ReLU-Drop0.6-32-Drop0.6-1-sigmoid, glorot_normal init),
       L2 weight regularizer 0.001 on the three kernels, ranking loss (all normal x abnormal hinge pairs of bag maxima,
       mean over normals) + 8e-5 * (sum of abnormal scores) + 8e-5 * (sum of squared temporal differences of abnormal
       scores), per-segment L2 feature normalisation, Adagrad(lr=0.01, eps=1e-8) are taken from the official code.
  [C6] wrappers return a dict {"frame": (B,T) prob, "logit": (B,T) pre-sigmoid, ...} for the shared training/eval loop.
       Batch order inside the shared loop is [normal..., abnormal...] (RTFM/MGFN official order). For Sultani the
       official order is [abnormal..., normal...]; its loss below indexes the halves explicitly, so order is irrelevant.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as torch_init
from einops import rearrange
from torch import einsum


# =====================================================================================================================
# RTFM (Tian et al., ICCV 2021) — official model.py
# =====================================================================================================================
def rtfm_weight_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1 or classname.find('Linear') != -1:
        torch_init.xavier_uniform_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0)


class _NonLocalBlockND(nn.Module):
    def __init__(self, in_channels, inter_channels=None, dimension=3, sub_sample=True, bn_layer=True):
        super(_NonLocalBlockND, self).__init__()
        assert dimension in [1, 2, 3]
        self.dimension = dimension
        self.sub_sample = sub_sample
        self.in_channels = in_channels
        self.inter_channels = inter_channels
        if self.inter_channels is None:
            self.inter_channels = in_channels // 2
            if self.inter_channels == 0:
                self.inter_channels = 1
        if dimension == 3:
            conv_nd = nn.Conv3d; max_pool_layer = nn.MaxPool3d(kernel_size=(1, 2, 2)); bn = nn.BatchNorm3d
        elif dimension == 2:
            conv_nd = nn.Conv2d; max_pool_layer = nn.MaxPool2d(kernel_size=(2, 2)); bn = nn.BatchNorm2d
        else:
            conv_nd = nn.Conv1d; max_pool_layer = nn.MaxPool1d(kernel_size=(2)); bn = nn.BatchNorm1d
        self.g = conv_nd(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1, stride=1, padding=0)
        if bn_layer:
            self.W = nn.Sequential(conv_nd(in_channels=self.inter_channels, out_channels=self.in_channels, kernel_size=1, stride=1, padding=0),
                                   bn(self.in_channels))
            nn.init.constant_(self.W[1].weight, 0)
            nn.init.constant_(self.W[1].bias, 0)
        else:
            self.W = conv_nd(in_channels=self.inter_channels, out_channels=self.in_channels, kernel_size=1, stride=1, padding=0)
            nn.init.constant_(self.W.weight, 0)
            nn.init.constant_(self.W.bias, 0)
        self.theta = conv_nd(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1, stride=1, padding=0)
        self.phi = conv_nd(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1, stride=1, padding=0)
        if sub_sample:
            self.g = nn.Sequential(self.g, max_pool_layer)
            self.phi = nn.Sequential(self.phi, max_pool_layer)

    def forward(self, x, return_nl_map=False):
        batch_size = x.size(0)
        g_x = self.g(x).view(batch_size, self.inter_channels, -1)
        g_x = g_x.permute(0, 2, 1)
        theta_x = self.theta(x).view(batch_size, self.inter_channels, -1)
        theta_x = theta_x.permute(0, 2, 1)
        phi_x = self.phi(x).view(batch_size, self.inter_channels, -1)
        f = torch.matmul(theta_x, phi_x)
        N = f.size(-1)
        f_div_C = f / N
        y = torch.matmul(f_div_C, g_x)
        y = y.permute(0, 2, 1).contiguous()
        y = y.view(batch_size, self.inter_channels, *x.size()[2:])
        W_y = self.W(y)
        z = W_y + x
        if return_nl_map:
            return z, f_div_C
        return z


class NONLocalBlock1D(_NonLocalBlockND):
    def __init__(self, in_channels, inter_channels=None, sub_sample=True, bn_layer=True):
        super(NONLocalBlock1D, self).__init__(in_channels, inter_channels=inter_channels, dimension=1,
                                              sub_sample=sub_sample, bn_layer=bn_layer)


class RTFMAggregate(nn.Module):
    def __init__(self, len_feature):
        super(RTFMAggregate, self).__init__()
        bn = nn.BatchNorm1d
        self.len_feature = len_feature
        self.conv_1 = nn.Sequential(nn.Conv1d(in_channels=len_feature, out_channels=512, kernel_size=3, stride=1, dilation=1, padding=1), nn.ReLU(), bn(512))
        self.conv_2 = nn.Sequential(nn.Conv1d(in_channels=len_feature, out_channels=512, kernel_size=3, stride=1, dilation=2, padding=2), nn.ReLU(), bn(512))
        self.conv_3 = nn.Sequential(nn.Conv1d(in_channels=len_feature, out_channels=512, kernel_size=3, stride=1, dilation=4, padding=4), nn.ReLU(), bn(512))
        # [C1] in_channels 2048 -> len_feature
        self.conv_4 = nn.Sequential(nn.Conv1d(in_channels=len_feature, out_channels=512, kernel_size=1, stride=1, padding=0, bias=False), nn.ReLU())
        # [C1] out_channels / BN 2048 -> len_feature (input stays 3*512 + 512 = 2048)
        self.conv_5 = nn.Sequential(nn.Conv1d(in_channels=2048, out_channels=len_feature, kernel_size=3, stride=1, padding=1, bias=False), nn.ReLU(), nn.BatchNorm1d(len_feature))
        self.non_local = NONLocalBlock1D(512, sub_sample=False, bn_layer=True)

    def forward(self, x):
        out = x.permute(0, 2, 1)
        residual = out
        out1 = self.conv_1(out)
        out2 = self.conv_2(out)
        out3 = self.conv_3(out)
        out_d = torch.cat((out1, out2, out3), dim=1)
        out = self.conv_4(out)
        out = self.non_local(out)
        out = torch.cat((out_d, out), dim=1)
        out = self.conv_5(out)
        out = out + residual
        out = out.permute(0, 2, 1)
        return out


class RTFMModel(nn.Module):
    """Official RTFM Model; forward returns the official 10-tuple + (logits) as last element."""

    def __init__(self, n_features, batch_size, num_segments=32):
        super(RTFMModel, self).__init__()
        self.batch_size = batch_size
        self.num_segments = num_segments
        self.k_abn = self.num_segments // 10
        self.k_nor = self.num_segments // 10
        self.Aggregate = RTFMAggregate(len_feature=n_features)  # [C1]
        self.fc1 = nn.Linear(n_features, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 1)
        self.drop_out = nn.Dropout(0.7)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.apply(rtfm_weight_init)

    def forward(self, inputs):
        out = inputs
        bs, ncrops, t, f = out.size()
        k_abn = min(self.k_abn, t); k_nor = min(self.k_nor, t)  # [C3]
        out = out.view(-1, t, f)
        out = self.Aggregate(out)
        out = self.drop_out(out)
        features = out
        scores = self.relu(self.fc1(features))
        scores = self.drop_out(scores)
        scores = self.relu(self.fc2(scores))
        scores = self.drop_out(scores)
        logits = self.fc3(scores)
        scores = self.sigmoid(logits)
        scores = scores.view(bs, ncrops, -1).mean(1)
        scores = scores.unsqueeze(dim=2)
        logits = logits.view(bs, ncrops, -1).mean(1)  # [C6] (ncrops=1: identical to the pre-sigmoid of `scores`)
        nb = self.batch_size * ncrops  # [C2]
        normal_features = features[0:nb]
        normal_scores = scores[0:self.batch_size]
        abnormal_features = features[nb:]
        abnormal_scores = scores[self.batch_size:]
        feat_magnitudes = torch.norm(features, p=2, dim=2)
        feat_magnitudes = feat_magnitudes.view(bs, ncrops, -1).mean(1)
        nfea_magnitudes = feat_magnitudes[0:self.batch_size]
        afea_magnitudes = feat_magnitudes[self.batch_size:]
        n_size = nfea_magnitudes.shape[0]
        if nfea_magnitudes.shape[0] == 1:  # inference, batch size 1
            afea_magnitudes = nfea_magnitudes
            abnormal_scores = normal_scores
            abnormal_features = normal_features
        select_idx = torch.ones_like(nfea_magnitudes)
        select_idx = self.drop_out(select_idx)
        afea_magnitudes_drop = afea_magnitudes * select_idx
        idx_abn = torch.topk(afea_magnitudes_drop, k_abn, dim=1)[1]
        idx_abn_feat = idx_abn.unsqueeze(2).expand([-1, -1, abnormal_features.shape[2]])
        abnormal_features = abnormal_features.view(n_size, ncrops, t, f)
        abnormal_features = abnormal_features.permute(1, 0, 2, 3)
        total_select_abn_feature = torch.zeros(0, device=inputs.device)
        for abnormal_feature in abnormal_features:
            feat_select_abn = torch.gather(abnormal_feature, 1, idx_abn_feat)
            total_select_abn_feature = torch.cat((total_select_abn_feature, feat_select_abn))
        idx_abn_score = idx_abn.unsqueeze(2).expand([-1, -1, abnormal_scores.shape[2]])
        score_abnormal = torch.mean(torch.gather(abnormal_scores, 1, idx_abn_score), dim=1)
        select_idx_normal = torch.ones_like(nfea_magnitudes)
        select_idx_normal = self.drop_out(select_idx_normal)
        nfea_magnitudes_drop = nfea_magnitudes * select_idx_normal
        idx_normal = torch.topk(nfea_magnitudes_drop, k_nor, dim=1)[1]
        idx_normal_feat = idx_normal.unsqueeze(2).expand([-1, -1, normal_features.shape[2]])
        normal_features = normal_features.view(n_size, ncrops, t, f)
        normal_features = normal_features.permute(1, 0, 2, 3)
        total_select_nor_feature = torch.zeros(0, device=inputs.device)
        for nor_fea in normal_features:
            feat_select_normal = torch.gather(nor_fea, 1, idx_normal_feat)
            total_select_nor_feature = torch.cat((total_select_nor_feature, feat_select_normal))
        idx_normal_score = idx_normal.unsqueeze(2).expand([-1, -1, normal_scores.shape[2]])
        score_normal = torch.mean(torch.gather(normal_scores, 1, idx_normal_score), dim=1)
        feat_select_abn = total_select_abn_feature
        feat_select_normal = total_select_nor_feature
        return (score_abnormal, score_normal, feat_select_abn, feat_select_normal, feat_select_abn, feat_select_abn,
                scores, feat_select_abn, feat_select_abn, feat_magnitudes, logits)


# --- official train.py losses ---------------------------------------------------------------------------------------
def rtfm_sparsity(arr, batch_size, lamda2):
    loss = torch.mean(torch.norm(arr, dim=0))
    return lamda2 * loss


def rtfm_smooth(arr, lamda1):
    arr2 = torch.zeros_like(arr)
    arr2[:-1] = arr[1:]
    arr2[-1] = arr[-1]
    loss = torch.sum((arr2 - arr) ** 2)
    return lamda1 * loss


class RTFM_loss(torch.nn.Module):
    def __init__(self, alpha, margin):
        super(RTFM_loss, self).__init__()
        self.alpha = alpha
        self.margin = margin
        self.criterion = torch.nn.BCELoss()

    def forward(self, score_normal, score_abnormal, nlabel, alabel, feat_n, feat_a):
        label = torch.cat((nlabel, alabel), 0)
        score = torch.cat((score_normal, score_abnormal), 0)
        score = score.squeeze()
        loss_cls = self.criterion(score, label)
        loss_abn = torch.abs(self.margin - torch.norm(torch.mean(feat_a, dim=1), p=2, dim=1))
        loss_nor = torch.norm(torch.mean(feat_n, dim=1), p=2, dim=1)
        loss_rtfm = torch.mean((loss_abn + loss_nor) ** 2)
        return loss_cls + self.alpha * loss_rtfm


class RTFMOfficial(nn.Module):
    """Wrapper: input (B,T,F) single crop -> dict. Training batch = [normal B/2, abnormal B/2]."""

    def __init__(self, n_features=1024, batch_size=32, num_segments=32):
        super().__init__()
        self.flag = "Train"
        self.m = RTFMModel(n_features, batch_size, num_segments)

    def forward(self, x):
        o = self.m(x.unsqueeze(1))
        return {"frame": o[6].squeeze(-1), "logit": o[10].squeeze(-1), "mag": o[9], "official": o}


class RTFMOfficialLoss(nn.Module):
    """official train.train(): RTFM_loss(0.0001, 100) + sparsity(abn scores, 8e-3) + smooth(abn scores, 8e-4)."""

    def __init__(self, batch_size=32, num_segments=32):
        super().__init__()
        self.bs, self.ns = batch_size, num_segments

    def forward(self, result, _label):
        score_abnormal, score_normal, feat_select_abn, feat_select_normal = result["official"][:4]
        scores = result["official"][6]
        _label = _label.float()
        assert _label[:self.bs].sum() == 0 and _label[self.bs:].min() == 1, "batch must be [normal, abnormal]"
        scores = scores.view(self.bs * self.ns * 2, -1).squeeze()
        abn_scores = scores[self.bs * self.ns:]
        nlabel = _label[0:self.bs]; alabel = _label[self.bs:]
        cost = RTFM_loss(0.0001, 100)(score_normal, score_abnormal, nlabel, alabel, feat_select_normal, feat_select_abn) \
            + rtfm_smooth(abn_scores, 8e-4) + rtfm_sparsity(abn_scores, self.bs, 8e-3)
        return cost, {"total_loss": cost}


# =====================================================================================================================
# MGFN (Chen et al., AAAI 2023) — official models/mgfn.py + utils/utils.py (option.py defaults)
# =====================================================================================================================
MGFN_DEFAULTS = dict(depths=(3, 3, 2), mgfn_types=("gb", "fb", "fb"), dropout_rate=0.7, mag_ratio=0.1, batch_size=16)


class MGFNLayerNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.g = nn.Parameter(torch.ones(1, dim, 1))
        self.b = nn.Parameter(torch.zeros(1, dim, 1))

    def forward(self, x):
        std = torch.var(x, dim=1, unbiased=False, keepdim=True).sqrt()
        mean = torch.mean(x, dim=1, keepdim=True)
        return (x - mean) / (std + self.eps) * self.g + self.b


def MGFNFeedForward(dim, repe=4, dropout=0.):
    return nn.Sequential(MGFNLayerNorm(dim), nn.Conv1d(dim, dim * repe, 1), nn.GELU(), nn.Dropout(dropout), nn.Conv1d(dim * repe, dim, 1))


class FOCUS(nn.Module):
    def __init__(self, dim, heads, dim_head=64, local_aggr_kernel=5):
        super().__init__()
        self.heads = heads
        inner_dim = dim_head * heads
        self.norm = nn.BatchNorm1d(dim)
        self.to_v = nn.Conv1d(dim, inner_dim, 1, bias=False)
        self.rel_pos = nn.Conv1d(heads, heads, local_aggr_kernel, padding=local_aggr_kernel // 2, groups=heads)
        self.to_out = nn.Conv1d(inner_dim, dim, 1)

    def forward(self, x):
        x = self.norm(x)
        b, c, *_, h = *x.shape, self.heads
        v = self.to_v(x)
        v = rearrange(v, 'b (c h) ... -> (b c) h ...', h=h)
        out = self.rel_pos(v)
        out = rearrange(out, '(b c) h ... -> b (c h) ...', b=b)
        return self.to_out(out)


class GLANCE(nn.Module):
    def __init__(self, dim, heads, dim_head=64, dropout=0.):
        super().__init__()
        self.heads = heads
        self.scale = dim_head ** -0.5
        inner_dim = dim_head * heads
        self.norm = MGFNLayerNorm(dim)
        self.to_qkv = nn.Conv1d(dim, inner_dim * 3, 1, bias=False)
        self.to_out = nn.Conv1d(inner_dim, dim, 1)
        self.attn = 0

    def forward(self, x):
        x = self.norm(x)
        shape, h = x.shape, self.heads
        x = rearrange(x, 'b c ... -> b c (...)')
        q, k, v = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(lambda t: rearrange(t, 'b (h d) n -> b h n d', h=h), (q, k, v))
        q = q * self.scale
        sim = einsum('b h i d, b h j d -> b h i j', q, k)
        self.attn = sim.softmax(dim=-1)
        out = einsum('b h i j, b h j d -> b h i d', self.attn, v)
        out = rearrange(out, 'b h n d -> b (h d) n', h=h)
        out = self.to_out(out)
        return out.view(*shape)


class MGFNBackbone(nn.Module):
    def __init__(self, *, dim, depth, heads, mgfn_type='gb', kernel=5, dim_headnumber=64, ff_repe=4, dropout=0., attention_dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            if mgfn_type == 'fb':
                attention = FOCUS(dim, heads=heads, dim_head=dim_headnumber, local_aggr_kernel=kernel)
            elif mgfn_type == 'gb':
                attention = GLANCE(dim, heads=heads, dim_head=dim_headnumber, dropout=attention_dropout)
            else:
                raise ValueError('unknown mhsa_type')
            self.layers.append(nn.ModuleList([nn.Conv1d(dim, dim, 3, padding=1), attention, MGFNFeedForward(dim, repe=ff_repe, dropout=dropout)]))

    def forward(self, x):
        for scc, attention, ff in self.layers:
            x = scc(x) + x
            x = attention(x) + x
            x = ff(x) + x
        return x


def MSNSD(features, scores, bs, batch_size, drop_out, ncrops, k):
    bc, t, f = features.size()
    k = min(k, t)  # [C3]
    scores = scores.view(bs, ncrops, -1).mean(1)
    scores = scores.unsqueeze(dim=2)
    nb = batch_size * ncrops  # [C2]
    normal_features = features[0:nb]
    normal_scores = scores[0:batch_size]
    abnormal_features = features[nb:]
    abnormal_scores = scores[batch_size:]
    feat_magnitudes = torch.norm(features, p=2, dim=2)
    feat_magnitudes = feat_magnitudes.view(bs, ncrops, -1).mean(1)
    nfea_magnitudes = feat_magnitudes[0:batch_size]
    afea_magnitudes = feat_magnitudes[batch_size:]
    n_size = nfea_magnitudes.shape[0]
    if nfea_magnitudes.shape[0] == 1:  # inference
        afea_magnitudes = nfea_magnitudes
        abnormal_scores = normal_scores
        abnormal_features = normal_features
    select_idx = torch.ones_like(nfea_magnitudes)  # [C4] official: .cuda()
    select_idx = drop_out(select_idx)
    afea_magnitudes_drop = afea_magnitudes * select_idx
    idx_abn = torch.topk(afea_magnitudes_drop, k, dim=1)[1]
    idx_abn_feat = idx_abn.unsqueeze(2).expand([-1, -1, abnormal_features.shape[2]])
    abnormal_features = abnormal_features.view(n_size, ncrops, t, f)
    abnormal_features = abnormal_features.permute(1, 0, 2, 3)
    total_select_abn_feature = torch.zeros(0, device=features.device)  # [C4]
    for abnormal_feature in abnormal_features:
        feat_select_abn = torch.gather(abnormal_feature, 1, idx_abn_feat)
        total_select_abn_feature = torch.cat((total_select_abn_feature, feat_select_abn))
    idx_abn_score = idx_abn.unsqueeze(2).expand([-1, -1, abnormal_scores.shape[2]])
    score_abnormal = torch.mean(torch.gather(abnormal_scores, 1, idx_abn_score), dim=1)
    select_idx_normal = torch.ones_like(nfea_magnitudes)  # [C4]
    select_idx_normal = drop_out(select_idx_normal)
    nfea_magnitudes_drop = nfea_magnitudes * select_idx_normal
    idx_normal = torch.topk(nfea_magnitudes_drop, k, dim=1)[1]
    idx_normal_feat = idx_normal.unsqueeze(2).expand([-1, -1, normal_features.shape[2]])
    normal_features = normal_features.view(n_size, ncrops, t, f)
    normal_features = normal_features.permute(1, 0, 2, 3)
    total_select_nor_feature = torch.zeros(0, device=features.device)  # [C4]
    for nor_fea in normal_features:
        feat_select_normal = torch.gather(nor_fea, 1, idx_normal_feat)
        total_select_nor_feature = torch.cat((total_select_nor_feature, feat_select_normal))
    idx_normal_score = idx_normal.unsqueeze(2).expand([-1, -1, normal_scores.shape[2]])
    score_normal = torch.mean(torch.gather(normal_scores, 1, idx_normal_score), dim=1)
    return score_abnormal, score_normal, total_select_abn_feature, total_select_nor_feature, scores


class MGFNModel(nn.Module):
    def __init__(self, *, channels=2048, batch_size=16, depths=(3, 3, 2), mgfn_types=("gb", "fb", "fb"), dropout_rate=0.7,
                 mag_ratio=0.1, classes=0, dims=(64, 128, 1024), lokernel=5, ff_repe=4, dim_head=64, dropout=0., attention_dropout=0.):
        super().__init__()
        init_dim, *_, last_dim = dims
        self.channels = channels  # [C1]
        self.mag_ratio = mag_ratio
        self.to_tokens = nn.Conv1d(channels, init_dim, kernel_size=3, stride=1, padding=1)
        mgfn_types = tuple(map(lambda t: t.lower(), mgfn_types))
        self.stages = nn.ModuleList([])
        for ind, (depth, mgfn_types_) in enumerate(zip(depths, mgfn_types)):
            is_last = ind == len(depths) - 1
            stage_dim = dims[ind]
            heads = stage_dim // dim_head
            self.stages.append(nn.ModuleList([
                MGFNBackbone(dim=stage_dim, depth=depth, heads=heads, mgfn_type=mgfn_types_, ff_repe=ff_repe, dropout=dropout, attention_dropout=attention_dropout),
                nn.Sequential(MGFNLayerNorm(stage_dim), nn.Conv1d(stage_dim, dims[ind + 1], 1, stride=1)) if not is_last else None]))
        self.to_logits = nn.Sequential(nn.LayerNorm(last_dim))
        self.batch_size = batch_size
        self.fc = nn.Linear(last_dim, 1)
        self.sigmoid = nn.Sigmoid()
        self.drop_out = nn.Dropout(dropout_rate)
        self.to_mag = nn.Conv1d(1, init_dim, kernel_size=3, stride=1, padding=1)

    def forward(self, video):
        k = 3
        bs, ncrops, t, c = video.size()
        x = video.view(bs * ncrops, t, c).permute(0, 2, 1)
        x_f = x[:, :self.channels, :]  # [C1]
        x_m = x[:, self.channels:, :]
        x_f = self.to_tokens(x_f)
        x_m = self.to_mag(x_m)
        x_f = x_f + self.mag_ratio * x_m
        for backbone, conv in self.stages:
            x_f = backbone(x_f)
            if conv is not None:
                x_f = conv(x_f)
        x_f = x_f.permute(0, 2, 1)
        x = self.to_logits(x_f)
        logits = self.fc(x)
        scores = self.sigmoid(logits)
        score_abnormal, score_normal, abn_feamagnitude, nor_feamagnitude, scores = MSNSD(x, scores, bs, self.batch_size, self.drop_out, ncrops, k)
        return score_abnormal, score_normal, abn_feamagnitude, nor_feamagnitude, scores, logits.view(bs, ncrops, -1).mean(1), \
            torch.norm(x, p=2, dim=2).view(bs, ncrops, -1).mean(1)


def mgfn_sparsity(arr, batch_size, lamda2):
    loss = torch.mean(torch.norm(arr, dim=0))
    return lamda2 * loss


def mgfn_smooth(arr, lamda1):
    arr1 = arr[:, :-1, :]
    arr2 = arr[:, 1:, :]
    loss = torch.sum((arr2 - arr1) ** 2)
    return lamda1 * loss


class ContrastiveLoss(nn.Module):
    def __init__(self, margin=200.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, output1, output2, label):
        euclidean_distance = F.pairwise_distance(output1, output2, keepdim=True)
        return torch.mean((1 - label) * torch.pow(euclidean_distance, 2) + (label) * torch.pow(torch.clamp(self.margin - euclidean_distance, min=0.0), 2))


class mgfn_loss(torch.nn.Module):
    def __init__(self, alpha):
        super(mgfn_loss, self).__init__()
        self.alpha = alpha
        self.criterion = torch.nn.BCELoss()
        self.contrastive = ContrastiveLoss()

    def forward(self, score_normal, score_abnormal, nlabel, alabel, nor_feamagnitude, abn_feamagnitude):
        label = torch.cat((nlabel, alabel), 0)
        score = torch.cat((score_normal, score_abnormal), 0)
        score = score.squeeze()
        seperate = len(abn_feamagnitude) / 2
        loss_cls = self.criterion(score, label)
        loss_con = self.contrastive(torch.norm(abn_feamagnitude, p=1, dim=2), torch.norm(nor_feamagnitude, p=1, dim=2), 1)
        loss_con_n = self.contrastive(torch.norm(nor_feamagnitude[int(seperate):], p=1, dim=2), torch.norm(nor_feamagnitude[:int(seperate)], p=1, dim=2), 0)
        loss_con_a = self.contrastive(torch.norm(abn_feamagnitude[int(seperate):], p=1, dim=2), torch.norm(abn_feamagnitude[:int(seperate)], p=1, dim=2), 0)
        return loss_cls + 0.001 * (0.001 * loss_con + loss_con_a + loss_con_n)


class MGFNOfficial(nn.Module):
    """Wrapper: appends the L2-magnitude channel exactly like the official dataset (train: of the 32 processed segments,
    test: of the raw snippets), input (B,T,F) single crop."""

    def __init__(self, n_features=1024, batch_size=16):
        super().__init__()
        self.flag = "Train"
        self.m = MGFNModel(channels=n_features, batch_size=batch_size, depths=MGFN_DEFAULTS["depths"], mgfn_types=MGFN_DEFAULTS["mgfn_types"],
                           dropout_rate=MGFN_DEFAULTS["dropout_rate"], mag_ratio=MGFN_DEFAULTS["mag_ratio"])

    def forward(self, x):
        mag = torch.norm(x, p=2, dim=-1, keepdim=True)
        o = self.m(torch.cat([x, mag], dim=-1).unsqueeze(1))
        return {"frame": o[4].squeeze(-1), "logit": o[5], "mag": o[6], "official": o}


class MGFNOfficialLoss(nn.Module):
    """official train.train(): mgfn_loss(0.0001) + smooth(scores, 8e-4) + sparsity(scores[:batch_size], 8e-3)."""

    def __init__(self, batch_size=16):
        super().__init__()
        self.bs = batch_size

    def forward(self, result, _label):
        score_abnormal, score_normal, abn_feamagnitude, nor_feamagnitude, scores = result["official"][:5]
        _label = _label.float()
        assert _label[:self.bs].sum() == 0 and _label[self.bs:].min() == 1, "batch must be [normal, abnormal]"
        loss_sparse = mgfn_sparsity(scores[:self.bs, :, :].view(-1), self.bs, 8e-3)
        loss_smooth = mgfn_smooth(scores, 8e-4)
        nlabel = _label[0:self.bs]; alabel = _label[self.bs:]
        cost = mgfn_loss(0.0001)(score_normal, score_abnormal, nlabel, alabel, nor_feamagnitude, abn_feamagnitude) + loss_smooth + loss_sparse
        return cost, {"total_loss": cost}


# =====================================================================================================================
# Sultani et al. (CVPR 2018) MIL ranking — PyTorch port of the official Keras code [C5]
# =====================================================================================================================
class SultaniMIL(nn.Module):
    def __init__(self, n_features=1024):
        super().__init__()
        self.flag = "Train"
        self.fc1 = nn.Linear(n_features, 512)
        self.fc2 = nn.Linear(512, 32)
        self.fc3 = nn.Linear(32, 1)
        self.drop = nn.Dropout(0.6)
        for l in (self.fc1, self.fc2, self.fc3):  # Keras init='glorot_normal', zero bias
            torch_init.xavier_normal_(l.weight)
            nn.init.zeros_(l.bias)

    def forward(self, x):
        n = torch.norm(x, p=2, dim=-1, keepdim=True)
        x = torch.where(n > 0, x / n.clamp_min(1e-12), x)  # official: temp_vect / norm(temp_vect) per segment
        h = self.drop(F.relu(self.fc1(x)))
        h = self.drop(self.fc2(h))  # official: Dense(32) has no activation
        logit = self.fc3(h).squeeze(-1)
        return {"frame": torch.sigmoid(logit), "logit": logit}

    def l2_penalty(self):
        return 0.001 * sum((l.weight ** 2).sum() for l in (self.fc1, self.fc2, self.fc3))


class SultaniLoss(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = [net]  # avoid registering as a sub-module

    def forward(self, result, _label):
        s = result["frame"]  # (B, 32)
        lab = _label.float()
        abn, nor = s[lab == 1], s[lab == 0]
        abn_max, nor_max = abn.max(dim=1)[0], nor.max(dim=1)[0]
        hinge = torch.clamp(1 - abn_max[None, :] + nor_max[:, None], min=0).sum(dim=1)  # per normal: sum over abnormal
        rank = hinge.mean()
        sparsity = abn.sum(dim=1).sum()
        smooth = ((abn[:, 1:] - abn[:, :-1]) ** 2).sum(dim=1).sum()
        cost = rank + 0.00008 * sparsity + 0.00008 * smooth + self.net[0].l2_penalty()
        return cost, {"total_loss": cost}


# =====================================================================================================================
def selftest():
    """[C1]/[C2]/[C4] equivalence: with the official configuration (2048-d, 10 crops) our modules must reproduce the
    official modules exactly (same weights, eval mode). Official files are imported from third_party/ in isolation."""
    import importlib.util
    import os
    import sys
    import types
    tp = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party")
    dev = torch.device("cpu")  # CPU only (no GPU use while recording); official .cuda() calls are patched to no-ops below
    torch.manual_seed(0)
    _cuda = torch.Tensor.cuda
    torch.Tensor.cuda = lambda self, *a, **k: self
    # --- RTFM
    spec = importlib.util.spec_from_file_location("rtfm_official_model", os.path.join(tp, "RTFM", "model.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    torch.set_default_tensor_type('torch.FloatTensor')
    bsz = 2
    off = mod.Model(2048, bsz).to(dev).eval()
    ours = RTFMModel(2048, bsz).to(dev).eval()
    miss = ours.load_state_dict({k.replace("Aggregate.", "Aggregate."): v for k, v in off.state_dict().items()}, strict=True)
    x = torch.randn(2 * bsz, 10, 32, 2048, device=dev)
    with torch.no_grad():
        a = off(x); b = ours(x)
    for i in range(10):
        assert torch.allclose(a[i], b[i], atol=1e-5), f"RTFM output {i} differs"
    print("RTFM official-equivalence (2048-d, 10-crop): PASS")
    # --- MGFN (stub visdom; official modules read option defaults from argv)
    sys.modules.setdefault("visdom", types.ModuleType("visdom"))
    sys.modules["visdom"].Visdom = object
    old_argv = sys.argv; sys.argv = ["x"]; old_path = list(sys.path); sys.path.insert(0, os.path.join(tp, "MGFN"))
    old_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        for m in ("option", "utils", "utils.utils", "models", "models.mgfn"):
            sys.modules.pop(m, None)
        spec = importlib.util.spec_from_file_location("mgfn_official", os.path.join(tp, "MGFN", "models", "mgfn.py"))
        mm = importlib.util.module_from_spec(spec); spec.loader.exec_module(mm)
        off = mm.mgfn().to(dev).eval()
        ours = MGFNModel(channels=2048, batch_size=off.batch_size).to(dev).eval()
        ours.load_state_dict(off.state_dict(), strict=True)
        x = torch.randn(1, 10, 32, 2049, device=dev)  # inference path (bs=1) with 10 crops
        with torch.no_grad():
            a = off(x); b = ours(x)
        for i in range(5):
            assert torch.allclose(a[i], b[i], atol=1e-5), f"MGFN output {i} differs"
        # training path with ncrops=10 (official batch layout) — dropout off in eval, so deterministic
        bs = off.batch_size
        x = torch.randn(2 * bs, 10, 32, 2049, device=dev)
        with torch.no_grad():
            a = off(x); b = ours(x)
        for i in range(5):
            assert torch.allclose(a[i], b[i], atol=1e-5), f"MGFN train-path output {i} differs"
        print("MGFN official-equivalence (2048-d, 10-crop, inference + batch path): PASS")
    finally:
        sys.argv = old_argv; sys.path[:] = old_path
        if old_cvd is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = old_cvd
    # --- single-crop 1024-d forward/backward smoke tests of the wrappers and losses
    for net, crit, B in ((RTFMOfficial(1024, 32), RTFMOfficialLoss(32), 32), (MGFNOfficial(1024, 16), MGFNOfficialLoss(16), 16)):
        net = net.to(dev).train()
        x = torch.randn(2 * B, 32, 1024, device=dev); y = torch.cat([torch.zeros(B), torch.ones(B)]).to(dev)
        r = net(x); loss, _ = crit(r, y); loss.backward()
        assert torch.isfinite(loss) and r["frame"].shape == (2 * B, 32)
        assert torch.allclose(torch.sigmoid(r["logit"]), r["frame"], atol=1e-6)
        net.eval()
        with torch.no_grad():
            r1 = net(torch.randn(1, 2, 1024, device=dev))  # short sequence (T=2 < k=3) must not crash
        assert r1["frame"].shape == (1, 2)
    net = SultaniMIL(1024).to(dev).train(); crit = SultaniLoss(net)
    x = torch.randn(60, 32, 1024, device=dev); y = torch.cat([torch.zeros(30), torch.ones(30)]).to(dev)
    r = net(x); loss, _ = crit(r, y); loss.backward()
    # hand check of the ranking term on a tiny example
    s = torch.tensor([[0.1, 0.2], [0.3, 0.1], [0.9, 0.5], [0.4, 0.8]]); lab = torch.tensor([0., 0., 1., 1.])
    exp_rank = ((max(0, 1 - 0.9 + 0.2) + max(0, 1 - 0.8 + 0.2)) + (max(0, 1 - 0.9 + 0.3) + max(0, 1 - 0.8 + 0.3))) / 2
    t = SultaniLoss(n := SultaniMIL(4)); got = t({"frame": s}, lab)[0] - n.l2_penalty() - 0.00008 * (1.4 + 1.2) - 0.00008 * (0.16 + 0.16)
    assert abs(float(got) - exp_rank) < 1e-5, (float(got), exp_rank)
    torch.Tensor.cuda = _cuda
    print("wrappers/losses smoke tests + Sultani ranking hand check: PASS")


if __name__ == "__main__":
    selftest()
