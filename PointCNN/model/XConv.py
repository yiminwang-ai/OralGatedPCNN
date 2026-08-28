from __future__ import division

import torch
import torch.nn as nn
from torch.nn.parameter import Parameter
import sys

sys.path.append("..")


class View(nn.Module):
    def __init__(self, shape):
        super(View, self).__init__()
        self.shape = shape

    def forward(self, x):
        return x.view(self.shape)


class XConv(torch.nn.Module):
    # def __init__(self, C_in : int, C_out : int, dims : int, K : int, P : int, C_mid : int, depth_multiplier : int) -> None:
    def __init__(self, setting, idx, K, dilation, P, C, C_pts_fts, depth_multiplier, with_X_transfomation,
                 with_global, sorting_method=None, late_bn=False):
        '''
        :param parent: dict, which stores "xconv_params" and "xdconv_params" and "xconv_output_dim" in the PointCNN structure to which they belong
        :param idx: XConv is the idx-th XConv layer in the PointCNN structure to which it belongs (idx starts counting from 0, including xdconv)
        :param K: hyperparameter of KNN
        :param C: dimension of feature
        :param dilation: dilation rate of KNN
        :param C_pts_fts: we will individually lift each point into C_pts_fts ("pts_fts" means features from points) dimension (corresponding to Step 2 of the XConv operator)
        :param P: num of representative points
        :param with_X_transfomation
        :param depth_multiplier:
        :param norm
        :param de_norm
        '''
        super(XConv, self).__init__()
        self.setting = setting
        self.idx = idx
        self.K = K
        self.dilation = dilation
        self.sorting_method = sorting_method
        self.with_X_transformation = with_X_transfomation
        self.P = P
        self.C = C
        self.C_pts_fts = C_pts_fts
        self.depth_multiplier = depth_multiplier
        self.late_bn = late_bn
        self.add_module(name='dense1',
                        module=torch.nn.Sequential(torch.nn.Linear(3, self.C_pts_fts), torch.nn.ELU()))
        self.add_module(name='BN1', module=torch.nn.BatchNorm1d(self.C_pts_fts, momentum=0.99))
        self.add_module(name='dense2',
                        module=torch.nn.Sequential(torch.nn.Linear(self.C_pts_fts, self.C_pts_fts), torch.nn.ELU()))
        self.add_module(name='BN2', module=torch.nn.BatchNorm1d(self.C_pts_fts, momentum=0.99))
        if self.with_X_transformation:
            self.add_module(name='x_trans_conv1', module=torch.nn.Sequential(torch.nn.Conv2d(in_channels=3, \
                                                                                             out_channels=self.K * self.K,
                                                                                             kernel_size=(1, self.K),
                                                                                             bias=False),
                                                                             torch.nn.ELU(), torch.nn.BatchNorm2d(
                    num_features=self.K * self.K)))

            self.add_module(name='x_trans_depthConv1', module=torch.nn.Sequential(
                torch.nn.Conv2d(in_channels=self.K, out_channels=self.K * self.K, kernel_size=(1, self.K), groups=K,
                                bias=False),
                torch.nn.ELU(), torch.nn.BatchNorm2d(num_features=self.K * self.K)))
            self.add_module(name='x_trans_depthConv2', module=torch.nn.Sequential(
                torch.nn.Conv2d(in_channels=self.K, out_channels=self.K * self.K, kernel_size=(1, self.K), groups=K,
                                bias=False),
                torch.nn.ELU(), torch.nn.BatchNorm2d(num_features=self.K * self.K)))

        self.with_global = (with_global and idx == (len(self.setting["xconv_params"]) - 1))
        if self.idx < len((self.setting["xconv_params"])):
            in_channels_fts_conv = self.C_pts_fts + self.setting["xconv_output_dim"][-1]
        else:
            in_channels_fts_conv = self.C_pts_fts + self.setting["xconv_output_dim"][-1]

        # ========= 全部删除 .to(device=config.device) =========
        self.add_module(name="fts_conv", module=torch.nn.Sequential(
            torch.nn.Conv2d(in_channels=in_channels_fts_conv,
                            out_channels=in_channels_fts_conv * self.depth_multiplier, kernel_size=(1, self.K),
                            groups=in_channels_fts_conv, bias=False),
            torch.nn.Conv2d(in_channels=self.depth_multiplier * in_channels_fts_conv, out_channels=self.C,
                            kernel_size=(1, 1), bias=False),
            torch.nn.ELU()))
        self.add_module(name="fts_conv_BN", module=torch.nn.BatchNorm1d(num_features=self.C))
        if self.with_global:
            # ========= 全部删除 .to(device=config.device) =========
            self.add_module(name="dense3", module=torch.nn.Sequential(
                torch.nn.Linear(3, self.C // 4),
                torch.nn.ELU(),
                View(shape=(-1, self.C // 4)),
                torch.nn.BatchNorm1d(num_features=self.C // 4),
                torch.nn.Linear(self.C // 4, self.C // 4),
                torch.nn.ELU(),
                torch.nn.BatchNorm1d(num_features=self.C // 4),
                View(shape=(-1, self.P, self.C // 4))))

    def forward(self, pts, fts, qrs):
        # 输入固定规格（batch=8，用于核验）
        # pts: [B=8, point_num=2048, 3]  原始全部点坐标 cuda:0
        # qrs: [B=8, P, 3]               下采样查询点坐标 cuda:0
        # fts: None / [B=8, point_num, C_in] 上层特征 cuda:0
        N = pts.shape[0]  # N = B = 8 【batchsize固定8】
        point_num = pts.shape[1]  # point_num = 2048

        # xconv operation 1: KNN获取邻域索引
        _, indices_dilated = self.knn_indices_general(qrs, pts, True)
        # indices_dilated shape: [B=8, P, K*dilation, 2]
        # 最后一维2 = [batch_idx, point_idx]，全部张量设备：cuda:0
        indices = indices_dilated[:, :, ::self.dilation, :]
        # 跳步取膨胀KNN，indices: [8, P, K, 2] cuda:0

        # ===================== BUG核心修复1：删除cpu+numpy，纯GPU索引计算 =====================
        # 废弃旧代码（会生成CPU索引导致设备报错）
        # indices = (indices.view(-1, 2)[:, 1].cpu() + torch.arange(...)).cpu().numpy()
        # 1. 展平所有查询点的邻域索引
        idx_point = indices.view(-1, 2)[:, 1]
        # idx_point shape: [8 * P * K,]  存储每个邻域对应的原始点下标，cuda:0
        total_elem = N * self.P * self.K  # 总元素数 = 8 * P * K，用于维度对齐校验
        # 2. 生成batch偏移：每个batch内点索引区间偏移量
        batch_offset = torch.arange(0, N * point_num, point_num, device=pts.device)
        # batch_offset shape: [8,] → [0,2048,4096,...,14336] cuda:0
        batch_offset = batch_offset.view(-1, 1).repeat(1, self.P * self.K).reshape(total_elem)
        # batch_offset shape: [8*P*K,] 与idx_point尺寸完全匹配 cuda:0
        # 3. 全局展平索引 = 批次偏移 + 单batch内点下标
        indices_gpu = idx_point + batch_offset
        # indices_gpu shape: [8*P*K,] 全部GPU张量，无CPU数据
        # ==================================================================================

        if self.sorting_method is not None:
            raise NotImplementedError

        # 取邻域原始坐标
        pts_flat = pts.contiguous().view(-1, 3)
        # pts_flat shape: [8*2048=16384, 3] cuda:0
        nn_pts = pts_flat[indices_gpu].view(N, self.P, self.K, 3)
        # nn_pts shape: [8, P, K, 3] 每个查询点的K个邻域坐标 cuda:0

        # 以查询点为中心，计算局部相对坐标
        nn_pts_center = qrs.unsqueeze(dim=2)
        # qrs: [8,P,3] → unsqueeze → [8, P, 1, 3]
        nn_pts_local_origin = nn_pts - nn_pts_center
        # nn_pts_local_origin: [8, P, K, 3] 相对坐标 cuda:0

        # ===================== 兜底设备修复：强制同步到输入pts设备，杜绝CPU张量 =====================
        nn_pts_local_origin = nn_pts_local_origin.to(pts.device)
        # ==========================================================================================

        # 邻域距离归一化
        knn_pts_len = torch.norm(nn_pts_local_origin, dim=3, keepdim=False).detach()
        # knn_pts_len: [8, P, K] 每个邻域点到中心距离
        nn_pts_max_len = torch.unsqueeze(torch.mean(knn_pts_len, dim=-1, keepdim=True), dim=-1)
        # 平均邻域距离：[8, P, 1, 1]
        nn_pts_local = nn_pts_local_origin / nn_pts_max_len
        # nn_pts_local: [8, P, K, 3] 归一化局部坐标 cuda:0

        # # ========== 核验调试代码，放在 dense1 前一行 ==========
        # print("=====设备核验=====")
        # print(f"nn_pts_local.device: {nn_pts_local.device}")
        # # 打印dense1权重设备
        # dense1 = self._modules["dense1"][0]
        # print(f"dense1.weight.device: {dense1.weight.device}")
        # print(f"dense1.bias.device: {dense1.bias.device}")
        # print("==================")

        # 原执行代码
        dense1_in = nn_pts_local.view(-1, 3)
        dense1_out = self._modules['dense1'].forward(dense1_in)


        # 局部坐标升维特征 dense1
        # nn_pts_local.view(-1,3) → [8*P*K, 3] cuda:0
        dense1_out = self._modules['dense1'].forward(nn_pts_local.view(-1, 3))
        # dense1_out: [8*P*K, C_pts_fts]
        nn_fts_from_pts_0 = self._modules['BN1'].forward(dense1_out).view(N, self.P, self.K, self.C_pts_fts)
        # nn_fts_from_pts_0: [8, P, K, C_pts_fts]

        # 二次映射局部特征 dense2
        nn_fts_from_pts_0_flat = nn_fts_from_pts_0.view(-1, self.C_pts_fts)
        dense2_out = self._modules['dense2'].forward(nn_fts_from_pts_0_flat)
        nn_fts_from_pts = self._modules['BN2'].forward(dense2_out).view(N, self.P, self.K, self.C_pts_fts)
        # nn_fts_from_pts: [8, P, K, C_pts_fts] 仅坐标生成的局部特征

        # 拼接上层传入特征（fts=None时跳过）
        if fts is None:
            nn_fts_input = nn_fts_from_pts
            # 无历史特征，输入仅局部坐标特征 [8,P,K,C_pts_fts]
        else:
            # 取上层特征对应邻域点
            fts_flat = fts.contiguous().view(N * point_num, -1)
            # fts_flat: [8*2048, C_prev]
            nn_fts_from_prev = fts_flat[indices_gpu].contiguous().view(N, self.P, self.K, -1)
            # nn_fts_from_prev: [8, P, K, C_prev]
            nn_fts_input = torch.cat([nn_fts_from_pts, nn_fts_from_prev], dim=-1)
            # nn_fts_input: [8, P, K, C_pts_fts + C_prev]

        # X变换分支
        if self.with_X_transformation:
            # 维度转置适配Conv2d: [B,P,K,3] → [B,3,P,K]
            nn_pts_local_T = nn_pts_local.transpose(1, 3).transpose(2, 3)  # [8,3,P,K]
            X_0 = self._modules["x_trans_conv1"].forward(nn_pts_local_T)
            # X_0: [8, K*K, P, 1]
            X_0_KK = X_0.view(N, self.K, self.K, self.P).transpose(1, 2).transpose(2, 3)  # [8,K,P,K]
            X_1 = self._modules['x_trans_depthConv1'].forward(X_0_KK)  # [8,K*K,P,1]
            X_1_KK = X_1.view(N, self.K, self.K, self.P).transpose(1, 2).transpose(2, 3)  # [8,K,P,K]
            X_2 = self._modules['x_trans_depthConv2'].forward(X_1_KK)  # [8,K*K,P,1]
            X_2_KK = X_2.view(N, self.K, self.K, self.P).transpose(1, 2).transpose(2, 3)  # [8,K,P,K]
            X_2_KK = X_2_KK.transpose(1, 2).transpose(2, 3)  # [8,P,K,K]
            # 特征对齐重排序
            fts_X = torch.matmul(X_2_KK, nn_fts_input)
            # fts_X: [8, P, K, C_total] C_total = C_pts_fts + C_prev
        else:
            fts_X = nn_fts_input

        # 特征卷积层 fts_conv 输入要求 [B, C, P, K]
        fts_X_T = fts_X.transpose(1, 3).transpose(2, 3)  # [8, C_total, P, K]
        fts_conv_out = self._modules['fts_conv'].forward(fts_X_T).transpose(1, 2).contiguous()
        # fts_conv_out: [8, P, K, C]
        fts_conv_3d = fts_conv_out.view(-1, self.C)
        fts_conv_3d = self._modules["fts_conv_BN"].forward(fts_conv_3d).view(N, self.P, self.C)
        # 最终单层输出特征 [8, P, C]

        if self.late_bn:
            raise NotImplementedError

        # 全局特征拼接分支（仅最后一层编码器生效）
        if self.with_global:
            fts_global = self._modules['dense3'].forward(qrs)  # [8, P, C//4]
            return torch.cat([fts_global, fts_conv_3d], dim=-1),indices  # [8, P, C + C//4]
        else:
            return fts_conv_3d,indices  # [8, P, C]

    def knn_indices_general(self, queries, points, sort=True):
        """

        :param queries:
        :param points:
        :param sort:
        :param unique:
        :return: (distances, indices): indicies is of shape (N,P,K,2); distances is of shape (N,P,K)
        """
        k = self.K * self.dilation
        queries_shape = queries.shape
        batch_size = queries_shape[0]
        point_num = queries_shape[1]
        Distance = XConv.batch_distance_matrix_general(queries, points)
        distances, point_indices = torch.topk(-Distance, k=k, sorted=sort)  # (N, P, K)
        # 修复：使用输入queries设备，移除config.device依赖
        batch_indices = torch.arange(batch_size, device=queries.device).view(-1, 1, 1, 1).repeat(1, point_num, k, 1)
        indices = torch.cat([batch_indices, torch.unsqueeze(point_indices, dim=3)], dim=3)
        distances = -distances
        return distances, indices  # shape of indices is (N, P, K, 2)

    # A shape is (batch_size, P_A, C), B shape is (batch_size, P_B, C)
    # D shape is (N, P_A, P_B)
    @staticmethod
    def batch_distance_matrix_general(A, B):
        r_A = torch.sum(A * A, dim=-1).unsqueeze_(dim=-1)
        r_B = torch.sum(B * B, dim=-1).unsqueeze_(dim=-1)
        m = torch.matmul(A, torch.transpose(B, -1, -2))
        D = r_A - 2 * m + torch.transpose(r_B, -1, -2)
        return D

    '''
    @staticmethod
    # add a big value to duplicate columns
    def prepare_for_unique_top_k(D, A):
        indices_duplicated = XConv.find_duplicate_columns(A)
        D += D.max().item() * indices_duplicated

    # A shape is (N, P,C)
    @staticmethod
    def find_duplicate_columns(A):
        N = A.shape[0]
        P = A.shape[1]
        indices_duplicated = torch.ones((N, 1, P))
        for idx in range(N):
            _, indices = np.unique(A[idx].cpu().numpy, return_index=True, axis=0)
            indices_duplicated[idx, :, indices] = 0
        return indices_duplicated

    '''

class GatedXConv(nn.Module):
    def __init__(self, in_c, out_c, k):
        super().__init__()
        self.xconv_sem = XConv(in_c, out_c, k)  # 语义主干
        self.xconv_geo = XConv(in_c, out_c//4, k) # 边界支路，通道更少
        # 门控生成
        self.gate = nn.Sequential(
            nn.Linear(in_c+3, out_c//4), # 融合坐标几何信息
            nn.ReLU(),
            nn.Linear(out_c//4, out_c),
            nn.Sigmoid() # 输出0~1权重
        )
        self.shortcut = nn.Linear(in_c, out_c)

    def forward(self, feat, pos):
        B,N,C = feat.shape
        sem = self.xconv_sem(feat, pos)
        geo = self.xconv_geo(feat, pos)
        # 拼接特征+坐标生成门控
        gate_in = torch.cat([feat, pos], dim=-1)
        gate = self.gate(gate_in) # [B,N,out_c]
        gated_geo = gate * geo
        out = sem + gated_geo + self.shortcut(feat)
        return out