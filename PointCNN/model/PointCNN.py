import torch.nn as nn
from .XConv import XConv, View
import math
import torch
import sys
sys.path.append("..")
from torch_geometric.nn import fps
from custom.module import SimpleGate,SimpleGateBottleneck

class PointCNN(nn.Module):
    """
    PointCNN 分割模型重构版
    清理冗余代码、统一注释规范、新增可开关模块
    输入张量统一格式: [B, N, C]
    B: batch size | N: 点数量 | C: 特征通道
    """
    sampling_method = ['random', 'fps']

    def __init__(self, setting: dict):
        super().__init__()
        self.setting = setting
        self.fts_is_None = self.setting['fts_is_None']
        self.xconv_params = self.setting['xconv_params']
        self.use_cross_res = setting.get("use_cross_res", False)  # N0-N3残差总开关
        self.with_X_transformation = setting['with_X_transformation']
        self.fc_params = setting['fc_params']
        self.links = [cfg["links"] for cfg in self.xconv_params]
        self.sampling = setting['sampling']
        prev_P = setting["sample_num"]
        self.xconv_output_dim = []

        # ===================== 1. 输入附加特征预处理分支 =====================
        # 输入附加特征 [B,N,data_dim-3] -> [B,N,C0]
        if not self.fts_is_None:
            in_dim = self.setting['data_dim'] - 3
            out_dim = self.setting['xconv_params'][0]['C']
            self.features_hd_generator = nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.ELU(),
                View((-1, out_dim)),
                nn.BatchNorm1d(out_dim),
                View((-1, self.setting["sample_num"], out_dim))
            )

        # ===================== 2. 编码器XConv层构建 =====================
        self.net = nn.Sequential()
        # 初始化每层输出通道记录
        init_c = 0 if self.fts_is_None else self.setting['xconv_params'][0]['C']
        self.xconv_output_dim.append(init_c)

        for layer_idx, layer_param in enumerate(self.setting['xconv_params']):
            K, D, P, C, _ = layer_param['K'], layer_param['D'], layer_param['P'], layer_param['C'], layer_param['links']
            # 下采样点数处理
            if P == -1:
                P = prev_P
            prev_P = P
            # 只有在最后一层+global开关打开的时候，才True
            with_global = (setting["with_global"] and layer_idx == len(self.xconv_params) - 1)

            # __init__
            if with_global and setting["compress_global"]:
                self.compress_global = nn.Sequential(
                    nn.Linear(C + C // 4, C),
                    nn.LayerNorm(C),
                    nn.ELU()
                )
            if with_global and setting["use_gate_fuse"]:
                # 要把1024变1280
                self.gate_proj=nn.Linear(C,C + C // 4)
                # 双门的时候叫gate_proj_q
                #self.gate_proj_v = nn.Linear(C + C // 4,C)

            # 计算XConv内部通道
            if layer_idx == 0:
                C_pts_fts = C // 2 if self.fts_is_None else C // 4
                depth_multiplier = 4
            else:
                C_prev = self.xconv_params[layer_idx - 1]['C']
                C_pts_fts = C_prev // 4
                depth_multiplier = math.ceil(C / C_prev)
            last_layer_flag = (layer_idx == len(self.setting['xconv_params']) - 1)
            # 构建XConv
            xconv_module = XConv(
                setting={"xconv_output_dim": self.xconv_output_dim, "xconv_params": self.xconv_params},
                idx=layer_idx, K=K, dilation=D, P=P, C=C,
                C_pts_fts=C_pts_fts, depth_multiplier=depth_multiplier,
                with_X_transfomation=self.with_X_transformation,
                with_global=with_global, sorting_method=None
            )
            self.net.add_module(f"layer{layer_idx}", xconv_module)
            # 记录输出通道
            # ✅ 修改后正确代码
            if last_layer_flag and with_global:
                if self.setting["compress_global"]:
                    self.xconv_output_dim.append(C)  # 压缩开启：真实通道1024
                else:
                    self.xconv_output_dim.append(C + C // 4)  # 关闭：1280
            else:
                self.xconv_output_dim.append(C)

        # ===================== 3. 解码器XDeConv + 可开关注意力门控 =====================
        self.use_gate_fuse = setting.get("use_gate_fuse", False)  # 跳跃门控开关
        self.att_gate_q = nn.ModuleList()  # 门控Q分支
        self.att_gate_v = nn.ModuleList()  # 门控V分支
        if "xdconv_params" in setting:
            self.xdconv_params = setting["xdconv_params"]
            for layer_idx, layer_param in enumerate(self.xdconv_params):
                K, D, pts_layer_idx, qrs_layer_idx = layer_param['K'], layer_param['D'], layer_param['pts_layer_idx'], layer_param['qrs_layer_idx']
                P = setting["xconv_params"][qrs_layer_idx]['P']
                C = setting["xconv_params"][qrs_layer_idx]['C']
                jump_C = self.xconv_output_dim[qrs_layer_idx + 1]

                C_prev = setting["xconv_params"][pts_layer_idx]['C']
                C_pts_fts = C_prev // 4
                xdconv_module = XConv(
                    setting={"xconv_output_dim": self.xconv_output_dim,
                             "xconv_params": self.xconv_params,  # 补上这一行
                             "xdconv_params": self.xdconv_params},
                    idx=len(self.xconv_params) + layer_idx, K=K, dilation=D, P=P, C=C,
                    C_pts_fts=C_pts_fts, depth_multiplier=1,
                    with_X_transfomation=self.with_X_transformation,
                    with_global=False, sorting_method=None
                )
                self.net.add_module(f"xdconv_layer{layer_idx}", xdconv_module)
                # 跳跃融合线性层
                fuse_in_c = self.xconv_output_dim[qrs_layer_idx + 1] + C
                fuse_seq = nn.Sequential(
                    nn.Linear(fuse_in_c, C),
                    View((-1, C, P)),
                    nn.BatchNorm1d(C),
                    View((-1, P, C))
                )
                self.net.add_module(f"xdconv_dense{layer_idx}", fuse_seq)

                # 新增：跳跃特征真实通道，因为最初始的时候，xconv_output_dim是init_C=0
                #C_jump_real = self.xconv_output_dim[qrs_layer_idx + 1]  # 1280

                # 门控层（仅开启use_gate_fuse才生效）
                # gate输入通道改为 C_jump_real
                if self.use_gate_fuse:

                    self.att_gate_q.append(SimpleGateBottleneck(C,ratio=4))
                    #self.att_gate_q.append(SimpleGate(C))
                    # 下面是双门控的
                    #self.att_gate_v.append(SimpleGateBottleneck(C,ratio=8))
                self.xconv_output_dim.append(C)



        # ===================== 4. FC预测头 + Dropout =====================
        prev_C = 0
        for layer_idx, layer_param in enumerate(self.fc_params):
            C, dropout_rate = layer_param['C'], layer_param['dropout_rate']
            # 获取输入点数与通道
            if "xdconv_params" in setting:
                last_qrs_idx = self.xdconv_params[-1]["qrs_layer_idx"]
                P = setting["xconv_params"][last_qrs_idx]["P"]
                prev_C = setting["xconv_params"][last_qrs_idx]["C"]
            else:
                P = setting["xconv_params"][-1]["P"]
                prev_C = self.setting["xconv_params"][-1]['C']
                if self.setting["with_global"]:
                    prev_C += (prev_C // 4)
            # 构建FC层
            dense_seq = nn.Sequential(
                nn.Linear(prev_C, C),
                View((-1, C)),
                nn.BatchNorm1d(C),
                View((-1, P, C))
            )

            self.net.add_module(f"dense{layer_idx}", dense_seq)
            self.net.add_module(f"fc_dropout_{layer_idx}", nn.Dropout(dropout_rate))
            prev_C = C

        # 最终分割输出
        self.net.add_module("logits", nn.Linear(self.fc_params[-1]["C"], self.setting["num_part"], bias=True))


    def interpolate_feats(self, source_pts, source_feats, target_pts):
        """
        特征插值函数（FPS专用，解决点不重合无法切片）
        Input:
            source_pts: [B, N1, 3] 稠密浅层点坐标（如N0原始点）
            source_feats: [B, N1, C1] 稠密点对应特征
            target_pts: [B, N2, 3] 当前层稀疏中心点qrs
        Output:
            interp: [B, N2, C1] 插值后与目标点匹配的特征
        """
        B, N1, _ = source_pts.shape
        _, N2, _ = target_pts.shape
        dist = torch.cdist(target_pts, source_pts)  # [B,N2,N1]
        val, idx = torch.topk(-dist, k=3, dim=-1)   # val/idx [B,N2,3]
        weight = torch.exp(val)
        weight = weight / weight.sum(dim=-1, keepdim=True)  # [B,N2,3]

        idx_exp = idx.unsqueeze(-1)  # [B,N2,3,1]
        feats_exp = source_feats.unsqueeze(1)  # [B,1,N1,C]
        src_gather = torch.gather(feats_exp, 2, idx_exp)  # [B,N2,3,C]
        interp = (src_gather * weight.unsqueeze(-1)).sum(dim=2)  # 压缩k=3维度 [B,N2,C]
        return interp

    def forward(self, input, return_intermediate=False):
        """
        前向传播
        input: [B, N, input_dim] 前3维XYZ，剩余附加特征
        return_intermediate: 是否返回中间特征（分类任务）
        return: seg任务 (logits, knn_idx)
            logits: [B, N, num_part] 逐点分割预测
            knn_idx: [B, N, K] 最后一层KNN索引
        """
        # 1. 拆分坐标与手工特征
        pts = input[:, :, :3]  # [B, N0, 3]
        if input.shape[-1] > 3:
            raw_fts = input[:, :, 3:]  # [B, N0, D] D=附加特征维度
        else:
            raw_fts = None

        # 2. 初始化全局存储列表（每层点、特征、KNN索引一一对应）
        layer_pts = [pts]  # layer_pts[0] = N0原始点 [B,N0,3]
        if self.fts_is_None:
            layer_fts = [raw_fts]  # 无手工特征，初始为None
        else:
            # 附加特征预处理输出 [B,N0,C0]
            layer_fts = [self.features_hd_generator(raw_fts)]
        layer_knn_idx = []  # 保存每层XConv返回的KNN索引

        # ===================== 编码器下采样循环 =====================
        for layer_idx, layer_param in enumerate(self.xconv_params):
            cur_pts = layer_pts[-1]   # 上一层完整稠密点 [B,N_prev,3]
            cur_fts = layer_fts[-1]   # 上一层特征，第一层为None，后续均为张量 [B,N_prev,C_prev]
            P = layer_param['P']
            # 生成当前层卷积中心点 qrs [B,N_curr,3]
            # 这层的点数P等于上一层的点数P，则无需下采样
            if P == -1 or (layer_idx > 0 and P == self.xconv_params[layer_idx - 1]['P']) or (layer_idx == 0 and P == self.setting["sample_num"]):
                qrs = layer_pts[-1]
            else:
                if self.sampling == 'random':
                    qrs = pts[:, :P, :]
                elif self.sampling == 'fps':
                    B_size, N_all, _ = pts.shape
                    batch = torch.arange(B_size, device=pts.device).view(-1,1).repeat(1,N_all).reshape(-1)
                    qrs_idx = fps(pts.reshape(-1,3), batch, ratio=P / N_all)
                    qrs = pts.reshape(-1,3)[qrs_idx].reshape(B_size, -1, 3)
                else:
                    raise NotImplementedError("Unknown sampling method")

            # XConv前向，输出当前中心点特征 + KNN索引
            fts, indices = getattr(self.net, f"layer{layer_idx}")(pts=cur_pts, fts=cur_fts, qrs=qrs)

            with_global = (self.setting["with_global"] and layer_idx == len(self.xconv_params) - 1)
            if with_global and self.setting["compress_global"]:
                fts = self.compress_global(fts)
            layer_knn_idx.append(indices)
            layer_pts.append(qrs)  # 存入当前稀疏中心点 [B,N_curr,3]

            # 已关闭编码器内部link融合，fts_list永久空，直接保存特征
            layer_fts.append(fts)  # fts: [B,N_curr,C_curr]


        # ===================== 解码器上采样循环（seg任务U型） =====================
        if hasattr(self, "xdconv_params"):
            for layer_idx, layer_param in enumerate(self.xdconv_params):
                pts_layer_idx = layer_param['pts_layer_idx'] #第一个是3
                qrs_layer_idx = layer_param['qrs_layer_idx'] #第一个是3
                C_target = self.setting["xconv_params"][qrs_layer_idx]['C'] #解码器的C
                # 深层输入点、深层特征
                #这边就有趣了，layer_pts[0]是原始点云，也就是得加1才能得到对应XConv的值
                pts_in = layer_pts[pts_layer_idx + 1]
                fts_in = layer_fts[pts_layer_idx + 1] if layer_idx == 0 else layer_fts[-1]
                # 跳跃对齐浅层点 qrs
                qrs_jump = layer_pts[qrs_layer_idx + 1]
                fts_jump = layer_fts[qrs_layer_idx + 1]  # 同分辨率浅层跳跃特征 [B,Nq,Cq]

                # XDeConv上采样解码
                fts_xdconv, indices = getattr(self.net, f"xdconv_layer{layer_idx}")(pts=pts_in, qrs=qrs_jump, fts=fts_in)
                layer_knn_idx.append(indices)

                # 跳跃融合：普通concat / 门控融合（use_gate_fuse=True）
                if self.use_gate_fuse:
                    # 先proj or 先gate
                    # 自带sigmoid分数[0,1]约束的gate

                    # 正向：主干调制浅层skip 8,128,1024
                    att_q = self.att_gate_q[layer_idx](fts_xdconv)

                    if layer_idx==0:
                        # 纯粹为了计算注意力升维
                        #att_q=self.gate_proj_q(att_q)
                        att_q = self.gate_proj(att_q) #最佳版本model叫做gate_proj
                    # else:
                    #     att_fts_xdconv=fts_xdconv

                    fts_jump_gated = att_q * fts_jump

                    # # 反向：浅层skip调制主干特征
                    # if layer_idx == 0:
                    #     # 纯粹为了计算注意力降维，d为降维的意思
                    #     att_fts_jump = self.gate_proj_v(fts_jump)
                    # else:
                    #     att_fts_jump = fts_jump
                    # att_v = self.att_gate_v[layer_idx](att_fts_jump)
                    # # fts_xdconv_gated = att_v * fts_xdconv
                    #
                    # # concat使用经过双向调制后的两组特征
                    # fts_concat = torch.cat([fts_xdconv_gated, fts_jump_gated], dim=-1)
                    fts_concat = torch.cat([fts_xdconv, fts_jump_gated], dim=-1)
                else:
                    fts_concat = torch.cat([fts_xdconv, fts_jump], dim=-1)

                # 线性降维融合
                fuse_module = getattr(self.net, f"xdconv_dense{layer_idx}")
                fts_fuse = fuse_module(fts_concat)
                layer_pts.append(qrs_jump)
                layer_fts.append(fts_fuse)

        # ===================== FC预测头前向 =====================
        feat_flow = [layer_fts[-1]]
        for layer_idx, layer_param in enumerate(self.fc_params):
            dense = getattr(self.net, f"dense{layer_idx}")
            dropout = getattr(self.net, f"fc_dropout_{layer_idx}")
            feat_flow.append(dense(feat_flow[-1]))
            feat_flow.append(dropout(feat_flow[-1]))
        final_feat = feat_flow[-1]  # [B,N,fc_C]

        # ===================== 任务分支输出 =====================
        logits = self.net.logits(final_feat)  # [B,N,num_part]
        if self.setting['task'] == 'cls':
            if self.training:
                out_feat = final_feat
            else:
                out_feat = final_feat.mean(dim=1, keepdim=True)
            return logits, out_feat if return_intermediate else logits
        elif self.setting['task'] == 'seg':
            # 取出最后一层KNN索引，去除多余维度 [B, N, K]
            final_knn_idx = layer_knn_idx[-1][:, :, :]
            return logits, final_knn_idx
        else:
            raise NotImplementedError("Only cls / seg task supported")


def build_pcnn_setting(args):
    """
    动态构建PointCNN配置字典
    开关控制：
        use_cross_res: bool 开启N0-N3残差
        use_gate_fuse: bool 开启解码器跳跃注意力门控
    """
    setting = dict()
    # 基础任务配置
    setting["num_part"] = args.num_part
    setting["sample_num"] = args.num_points
    setting["data_dim"] = args.input_dim
    setting["task"] = "seg"
    setting["sampling"] = "fps"
    setting["with_X_transformation"] = True
    setting["with_global"] = True
    # 可切换模块总开关，训练时直接修改args传入即可

    setting["use_gate_fuse"] = getattr(args, "use_gate_fuse", False)
    setting["compress_global"] = getattr(args, "compress_global", False)


    x = 8
    xconv_param_name = ('K', 'D', 'P', 'C', 'links')
    # 编码器全部关闭内部link融合，避免通道爆炸
    setting["xconv_params"] = [
        dict(zip(xconv_param_name, (args.k, 1, 2048, 32 * x, []))),
        dict(zip(xconv_param_name, (12, 2, 768, 32 * x, []))),
        dict(zip(xconv_param_name, (16, 2, 384, 64 * x, []))),
        dict(zip(xconv_param_name, (16, 6, 128, 128 * x, [])))
    ]
    # 解码器U型跳跃配置
    xdconv_param_name = ('K', 'D', 'pts_layer_idx', 'qrs_layer_idx')
    setting["xdconv_params"] = [
        dict(zip(xdconv_param_name, (16, 6, 3, 3))),
        dict(zip(xdconv_param_name, (16, 6, 3, 2))),
        dict(zip(xdconv_param_name, (12, 6, 2, 1))),
        dict(zip(xdconv_param_name, (8, 6, 1, 0))),
        dict(zip(xdconv_param_name, (8, 4, 0, 0)))
    ]
    # FC层配置
    fc_param_name = ('C', 'dropout_rate')
    setting["fc_params"] = [
        dict(zip(fc_param_name, (32 * x, args.dropout))),
        dict(zip(fc_param_name, (32 * x, args.dropout)))
    ]
    # 自动判断是否存在手工附加特征
    setting['fts_is_None'] = (args.input_dim <= 3)
    return setting