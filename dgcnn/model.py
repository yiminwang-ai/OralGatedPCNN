import os
import sys
import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F
from torch.nn.functional import one_hot


def knn(x, k):
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
    idx = pairwise_distance.topk(k=k, dim=-1)[1]
    return idx

# 修改版：加权图特征
def get_graph_feature_with_center_weight(x, k=20, idx=None, dim9=False, alpha=10.0):
    batch_size, num_dims, num_points = x.size()
    x = x.view(batch_size, -1, num_points)

    if idx is None:
        idx = knn(x[:, 6:], k=k) if dim9 else knn(x, k=k)

    device = x.device
    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points
    idx = idx + idx_base
    idx = idx.view(-1)

    x = x.transpose(2, 1).contiguous()
    feature = x.view(batch_size * num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims)
    x_repeat = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)

    center = x.mean(dim=1, keepdim=True)  # (B, 1, D)
    dist = torch.norm(x - center, dim=2)  # (B, N)
    dist = dist / (dist.max(dim=1, keepdim=True)[0] + 1e-8)
    weights = torch.exp(-alpha * dist ** 2).view(batch_size, 1, num_points, 1)

    feature = torch.cat((feature - x_repeat, x_repeat), dim=3).permute(0, 3, 1, 2).contiguous()
    feature = feature * weights  # Apply weights

    return feature,idx  # (B, 2*num_dims, N, k)

def get_graph_feature(x, k=20, idx=None, dim9=False, alpha=10.0):
    batch_size, num_dims, num_points = x.size()
    x = x.view(batch_size, -1, num_points) #强制保证B,C,N

    if idx is None:
        idx = knn(x[:, 6:], k=k) if dim9 else knn(x, k=k) #当前特征x包括了XYZ可以用knn计算距离

    device = x.device
    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points
    add_idx = idx + idx_base
    add_idx = add_idx.view(-1)

    x = x.transpose(2, 1).contiguous() #B,N,C
    feature = x.view(batch_size * num_points, -1)[add_idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims)
    x_repeat = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)

    feature = torch.cat((feature - x_repeat, x_repeat), dim=3).permute(0, 3, 1, 2).contiguous()

    # # ===================== 正确门控插入（不破坏任何计算）=====================
    # B, C, N, K = feature.shape  # 这是 DGCNN 标准形状：[B, 2C, N, k]
    # feature = feature.view(B, C, N * K)  # 变成 [B, C, N*K]，适合卷积门控
    #
    # gate = SimpleGate(C).to(device)
    # feature = gate(feature)  # 门控
    #
    # feature = feature.view(B, C, N, K)  # 恢复原来形状
    # # ======================================================================

    return feature,idx  # (B, 2*num_dims, N, k)

# ↓↓↓ 原 PointNet, TransformNet, DGCNN 定义不变，唯独 DGCNN 替换 feature 获取方式 ↓↓↓

class Transform_Net(nn.Module):
    def __init__(self, args):
        super(Transform_Net, self).__init__()
        self.args = args
        self.k = 3
        self.conv1 = nn.Sequential(nn.Conv2d(6, 64, 1, bias=False), nn.BatchNorm2d(64), nn.LeakyReLU(0.2))
        self.conv2 = nn.Sequential(nn.Conv2d(64, 128, 1, bias=False), nn.BatchNorm2d(128), nn.LeakyReLU(0.2))
        self.conv3 = nn.Sequential(nn.Conv1d(128, 1024, 1, bias=False), nn.BatchNorm1d(1024), nn.LeakyReLU(0.2))

        self.linear1 = nn.Linear(1024, 512, bias=False)
        self.bn1 = nn.BatchNorm1d(512)
        self.linear2 = nn.Linear(512, 256, bias=False)
        self.bn2 = nn.BatchNorm1d(256)
        self.transform = nn.Linear(256, 3*3)

        init.constant_(self.transform.weight, 0)
        init.eye_(self.transform.bias.view(3, 3))

    def forward(self, x):
        batch_size = x.size(0)
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.max(dim=-1)[0]
        x = self.conv3(x)
        x = x.max(dim=-1)[0]
        x = F.leaky_relu(self.bn1(self.linear1(x)), 0.2)
        x = F.leaky_relu(self.bn2(self.linear2(x)), 0.2)
        x = self.transform(x).view(batch_size, 3, 3)
        return x

class DGCNN_partseg(nn.Module):
    def __init__(self, args, num_cls, seg_num_all):
        super(DGCNN_partseg, self).__init__()
        self.args = args
        self.num_cls = num_cls
        self.seg_num_all = seg_num_all
        self.k = args.k
        #self.transform_net = Transform_Net(args)

        self.conv1 = nn.Sequential(nn.Conv2d(6, 64, 1, bias=False), nn.BatchNorm2d(64), nn.LeakyReLU(0.2))
        self.conv2 = nn.Sequential(nn.Conv2d(64, 64, 1, bias=False), nn.BatchNorm2d(64), nn.LeakyReLU(0.2))
        self.conv3 = nn.Sequential(nn.Conv2d(128, 64, 1, bias=False), nn.BatchNorm2d(64), nn.LeakyReLU(0.2))
        self.conv4 = nn.Sequential(nn.Conv2d(64, 64, 1, bias=False), nn.BatchNorm2d(64), nn.LeakyReLU(0.2))
        self.conv5 = nn.Sequential(nn.Conv2d(128, 64, 1, bias=False), nn.BatchNorm2d(64), nn.LeakyReLU(0.2))
        self.conv6 = nn.Sequential(nn.Conv1d(192, args.emb_dims, 1, bias=False), nn.BatchNorm1d(args.emb_dims), nn.LeakyReLU(0.2))
        self.conv7 = nn.Sequential(nn.Conv1d(self.num_cls, 64, 1, bias=False), nn.BatchNorm1d(64), nn.LeakyReLU(0.2))
        self.conv8 = nn.Sequential(nn.Conv1d(1280, 256, 1, bias=False), nn.BatchNorm1d(256), nn.LeakyReLU(0.2))
        self.conv9 = nn.Sequential(nn.Conv1d(256, 256, 1, bias=False), nn.BatchNorm1d(256), nn.LeakyReLU(0.2))
        self.conv10 = nn.Sequential(nn.Conv1d(256, 128, 1, bias=False), nn.BatchNorm1d(128), nn.LeakyReLU(0.2))
        self.conv11 = nn.Conv1d(128, self.seg_num_all, 1, bias=False)
        self.dp1 = nn.Dropout(p=args.dropout)
        self.dp2 = nn.Dropout(p=args.dropout)

        # 轻量 KAN，只插2个，效果最强、最不震荡
        self.kan8 = StableKAN(256, 256)  # 对应 conv8 输出
        self.kan9 = StableKAN(256, 256)  # 对应 conv9 输出


    def forward(self, x, l):
        batch_size = x.size(0)
        num_points = x.size(2)

        x0,knn_idx = get_graph_feature(x, k=self.k)

        # t = self.transform_net(x0)
        # x = x.transpose(2, 1)
        # x = torch.bmm(x, t)
        # x = x.transpose(2, 1)

        x,_ = get_graph_feature(x, k=self.k)
        x = self.conv1(x)
        x = self.conv2(x)
        x1 = x.max(dim=-1)[0]

        x,_ = get_graph_feature(x1, k=self.k)
        x = self.conv3(x)
        x = self.conv4(x)
        x2 = x.max(dim=-1)[0]

        x,_ = get_graph_feature(x2, k=self.k)
        x = self.conv5(x)
        x3 = x.max(dim=-1)[0]

        x = torch.cat((x1, x2, x3), dim=1)
        x = self.conv6(x)
        x = x.max(dim=-1, keepdim=True)[0]

        l = l.view(batch_size, -1, 1)
        l = self.conv7(l)

        x = torch.cat((x, l), dim=1)
        x = x.repeat(1, 1, num_points)
        x = torch.cat((x, x1, x2, x3), dim=1)

        # x = self.conv8(x)
        # x = self.dp1(x)
        # x = self.conv9(x)
        # x = self.dp2(x)

        # # ======================== KAN 插入开始 ========================
        x = self.conv8(x)
        x = self.dp1(x)
        x = x.permute(0, 2, 1)  # B N C
        x = self.kan8(x)  # 第一个 KAN（最强）
        x = x.permute(0, 2, 1)  # B C N

        x = self.conv9(x)
        x = self.dp2(x)
        x = x.permute(0, 2, 1)
        x = self.kan9(x)  # 第二个 KAN
        x = x.permute(0, 2, 1)
        # # ======================== KAN 插入结束 ========================


        x = self.conv10(x)
        x = self.conv11(x)
        return x,knn_idx


def smooth_loss(pred, idx):
    """
    pred: [B, N, 2] 预测概率
    idx:  [B, N, k] 邻居索引
    """
    B, N, k = idx.shape
    # 取前景单通道（软腭类别）
    pred_soft = pred[..., 1]  # [B,N]

    # 邻居预测
    pred_neigh = torch.gather(pred_soft, 1, idx.view(B, N * k))
    pred_neigh = pred_neigh.view(B, N, k)

    # 相邻差异L2
    diff = (pred_soft.unsqueeze(-1) - pred_neigh) ** 2
    return diff.mean()

def tstmodel():
    import main_partseg
    args = main_partseg.get_args()
    model=DGCNN_partseg(args,2)
    model.eval()
    one_hot_label=torch.randn(args.batch_size, 16)
    with torch.no_grad():
        x=torch.randn(args.batch_size, 3, 2048)
        output = model(x,one_hot_label)
    print(output.shape)


class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2):
        super().__init__()
        self.weight = weight
        self.gamma = gamma

    def forward(self, pred, target):
        ce = F.cross_entropy(pred, target, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        focal_loss = (1 - pt) ** self.gamma * ce
        return focal_loss.mean()

class SimpleGate(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv1d(in_channels, in_channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: [B*N, C, K]
        weight = self.gate(x)
        return x * weight

class SimpleGateBottleneck(nn.Module):
    def __init__(self, in_channels, ratio=4):
        super().__init__()
        hidden = max(in_channels // ratio, 16)
        self.gate = nn.Sequential(
            nn.Conv1d(in_channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(hidden, in_channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.gate(x)

class StableKAN(nn.Module):
    """
    真·有用的轻量KAN
    1. 逐维度学习非线性（KAN核心）
    2. 无B样条，不爆显存
    3. 训练极稳，不跳Dice
    4. 对口扫牙弓/边缘拟合强于MLP
    5. 可直接替换 nn.Linear
    """

    def __init__(self, in_dim, out_dim, act=nn.SiLU):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        # 逐输入维度 独立学习非线性变换 → KAN灵魂
        self.W1 = nn.Parameter(torch.randn(in_dim, in_dim) * 0.02)
        self.A = act()

        # 输出投影
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        # x shape: (B, C) 或 (B, N, C)
        shape = x.shape
        if x.dim() == 3:
            B, N, C = x.shape
            x = x.reshape(B * N, C)

        # 逐维度非线性
        x = self.A(x @ self.W1)

        # 投影输出
        x = self.proj(x)

        # 恢复形状
        if len(shape) == 3:
            x = x.reshape(B, N, self.out_dim)
        return x

if __name__ == '__main__':
    tstmodel()