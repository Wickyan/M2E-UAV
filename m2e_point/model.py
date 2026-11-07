import torch
from torch import nn

class BaselineEdgeConv(nn.Module):
    def __init__(self, in_channels, out_channels, k=16):
        super().__init__()
        self.k = int(k)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )

    def forward(self, x):
        batch_size, _, num_points = x.shape
        k = min(self.k, num_points)
        if k < 1:
            raise ValueError("BaselineEdgeConv requires at least one point.")

        inner = -2.0 * torch.matmul(x.transpose(2, 1), x)
        xx = torch.sum(x ** 2, dim=1, keepdim=True)
        pairwise_distance = -xx - inner - xx.transpose(2, 1)
        idx = pairwise_distance.topk(k=k, dim=-1)[1]

        idx_base = torch.arange(0, batch_size, device=x.device).view(-1, 1, 1) * num_points
        idx = (idx + idx_base).reshape(-1)

        x_t = x.transpose(2, 1).contiguous()
        feature = x_t.view(batch_size * num_points, -1)[idx, :]
        feature = feature.view(batch_size, num_points, k, -1)
        center = x_t.view(batch_size, num_points, 1, -1).repeat(1, 1, k, 1)
        feature = torch.cat((feature - center, center), dim=3).permute(0, 3, 1, 2).contiguous()
        return self.conv(feature).max(dim=-1)[0]


class BaselineFiLM(nn.Module):
    def __init__(self, imu_dim, feature_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(imu_dim, feature_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim // 2, feature_dim * 2),
        )

    def forward(self, global_feat, imu):
        gamma, beta = torch.chunk(self.mlp(imu), 2, dim=1)
        return global_feat * (1.0 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)


class M2EPointBaselineSegNet(nn.Module):
    """Original M2E-Point EdgeConv segmentation baseline, with optional IMU-FiLM."""

    def __init__(self, in_channels=4, imu_channels=10, k=16, use_imu=False):
        super().__init__()
        self.use_imu = bool(use_imu)
        self.edge_conv1 = BaselineEdgeConv(in_channels, 64, k=k)
        self.edge_conv2 = BaselineEdgeConv(64, 128, k=k)
        self.conv3 = nn.Sequential(
            nn.Conv1d(128, 256, kernel_size=1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
        )
        self.film = BaselineFiLM(imu_channels, 256) if self.use_imu else None
        self.conv4 = nn.Sequential(
            nn.Conv1d(256 + 128, 128, kernel_size=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
        )
        self.conv5 = nn.Sequential(
            nn.Conv1d(128, 64, kernel_size=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )
        self.conv6 = nn.Conv1d(64, 1, kernel_size=1)

    def forward(self, points, imu=None):
        x = points.transpose(1, 2).contiguous()
        local = self.edge_conv2(self.edge_conv1(x))
        global_feat = self.conv3(local).max(dim=2, keepdim=True)[0]
        if self.film is not None:
            if imu is None:
                raise ValueError("M2E-Point+IMU baseline requires imu input.")
            global_feat = self.film(global_feat, imu)
        global_expanded = global_feat.expand(-1, -1, points.size(1))
        feat = torch.cat([local, global_expanded], dim=1)
        logits = self.conv6(self.conv5(self.conv4(feat))).squeeze(1)
        return {"seg_logits": logits}

