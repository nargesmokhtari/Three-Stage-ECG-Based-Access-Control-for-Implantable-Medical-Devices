import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import TRIPLET_MARGIN

class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock1D, self).__init__()

        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels, in_channels, kernel_size=7, stride=stride, padding=3,
                      groups=in_channels, bias=False),
            nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(out_channels, out_channels, kernel_size=7, stride=1, padding=3,
                      groups=out_channels, bias=False),
            nn.Conv1d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels)
        )

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ECGTimeDomainBackbone(nn.Module):
    def __init__(self):
        super(ECGTimeDomainBackbone, self).__init__()
        self.init_conv = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=11, stride=2, padding=5, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU()
        )
        self.layer1 = ResidualBlock1D(32, 64, stride=2)
        self.layer2 = ResidualBlock1D(64, 128, stride=2)
        self.layer3 = ResidualBlock1D(128, 256, stride=2)

    def forward(self, x, return_sequential=False):

        out = self.init_conv(x)
        out = self.layer1(out)
        out = self.layer2(out)
        features_seq = self.layer3(out)

        if return_sequential:
            return features_seq
        return F.adaptive_avg_pool1d(features_seq, 1).squeeze(-1)


class ImpersonationHead(nn.Module):
    def __init__(self, backbone, emb_dim=64):
        super().__init__()
        self.backbone = backbone
        self.projector = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Linear(128, emb_dim))

    def forward(self, x):
        feat = self.backbone(x, return_sequential=False)
        return F.normalize(self.projector(feat), p=2, dim=1)


class _SequentialBinaryHead(nn.Module):
    def __init__(self, backbone, pooled_len=4):
        super().__init__()
        self.backbone = backbone
        self.extra_conv = ResidualBlock1D(256, 128)
        self.pool = nn.AdaptiveAvgPool1d(pooled_len)
        self.projector = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * pooled_len, 64), nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, 1))

    def forward(self, x):
        seq = self.backbone(x, return_sequential=True)
        seq = self.extra_conv(seq)
        pooled = self.pool(seq)
        return self.projector(pooled).squeeze(1)


class ReplayHead(_SequentialBinaryHead):   pass


def fft_lag_features(x):
    a, b = x[:, 0].float(), x[:, 1].float()
    a = a - a.mean(dim=-1, keepdim=True)
    b = b - b.mean(dim=-1, keepdim=True)
    w = a.size(-1)
    n = 2 * w - 1
    corr = torch.fft.irfft(torch.fft.rfft(a, n=n) * torch.fft.rfft(b, n=n).conj(), n=n)
    corr = torch.cat((corr[:, -(w-1):], corr[:, :w]), dim=-1)
    denom = (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-8)
    mag, index = (corr.abs() / denom[:, None]).max(dim=-1)
    lag = (index.float() - (w-1)) / max(1, w-1)
    lag = torch.where(mag > 1e-8, lag, torch.zeros_like(lag))
    return torch.stack((lag, mag.clamp(0, 1)), dim=-1)


class DistanceHead(_SequentialBinaryHead):
    def __init__(self, backbone, pooled_len=4):
        super().__init__(backbone, pooled_len)
        self.projector = nn.Sequential(nn.Linear(128 * pooled_len + 2, 64),
                                       nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x):
        seq = self.backbone(x, return_sequential=True)
        pooled = self.pool(self.extra_conv(seq)).flatten(1)
        return self.projector(torch.cat((pooled, fft_lag_features(x).to(pooled.dtype)), dim=1)).squeeze(1)


class AdvancedMultiTaskECG(nn.Module):
    def __init__(self, backbone, pooled_len=4):
        super(AdvancedMultiTaskECG, self).__init__()
        self.backbone = backbone

        self.impersonation_projector = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 64))

        self.replay_extra_conv = ResidualBlock1D(256, 128)
        self.replay_pool = nn.AdaptiveAvgPool1d(pooled_len)
        self.replay_projector = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * pooled_len, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))


        self.distance_extra_conv = ResidualBlock1D(256, 128)
        self.distance_pool = nn.AdaptiveAvgPool1d(pooled_len)
        self.distance_projector = nn.Sequential(
            nn.Linear(128 * pooled_len + 2, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x, task='all'):
        feat_seq = self.backbone(x, return_sequential=True)
        feat_gap = F.adaptive_avg_pool1d(feat_seq, 1).squeeze(-1)

        def imp_out():
            return F.normalize(self.impersonation_projector(feat_gap), p=2, dim=1)

        def replay_out():
            seq = self.replay_extra_conv(feat_seq)
            pooled = self.replay_pool(seq)
            return self.replay_projector(pooled).squeeze(1)

        def distance_out():
            seq = self.distance_extra_conv(feat_seq)
            pooled = self.distance_pool(seq)
            return self.distance_projector(torch.cat((pooled.flatten(1), fft_lag_features(x).to(pooled.dtype)), dim=1)).squeeze(1)

        if task == 'impersonation':
            return imp_out()
        elif task == 'replay':
            return replay_out()
        elif task == 'distance':
            return distance_out()

        return {'impersonation': imp_out(), 'replay': replay_out(), 'distance': distance_out()}


class TripletLoss(nn.Module):
    def __init__(self, margin=TRIPLET_MARGIN):
        super().__init__(); self.m = margin

    def forward(self, a, p, n):
        dp = F.pairwise_distance(a, p)
        dn = F.pairwise_distance(a, n)
        return F.relu(dp - dn + self.m).mean()


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def count_all_params(m):
    return sum(p.numel() for p in m.parameters())
