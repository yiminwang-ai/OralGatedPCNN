#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@Original Author: An Tao, Pengliang Ji
@Original Contact: ta19@mails.tsinghua.edu.cn, jpl1723@buaa.edu.cn
@Time: 2021/7/20 7:49 PM

@Author: Yimin Wang
@Contact: wangyiming80@outlook.com
@Time: 2026/5/8 11:49 PM
"""

from __future__ import print_function
import os
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from tqdm import tqdm

from data import ShapeNetPart
from model import DGCNN_partseg, smooth_loss, FocalLoss
import numpy as np
from torch.utils.data import DataLoader
from util import cal_loss, IOStream
import sklearn.metrics as metrics
from plyfile import PlyData, PlyElement
import yaml

from torch.amp import autocast, GradScaler

from custom import metric, loss_func, model_util


# ============================== 全局配置 ==============================
global class_cnts
class_indexs = np.zeros((16,), dtype=int)
global visual_warning
visual_warning = True

class_choices = ['Maxillary']
seg_num = [2]
index_start = [0]
seg_classes = {'Maxillary': [0, 1]}

seg_label_to_cat = {}
for cat in seg_classes.keys():
    for label in seg_classes[cat]:
        seg_label_to_cat[label] = cat


def _init_(args):
    if not os.path.exists('outputs'):
        os.makedirs('outputs')
    if not os.path.exists('outputs/'+args.exp_name):
        os.makedirs('outputs/'+args.exp_name)
    if not os.path.exists('outputs/'+args.exp_name+'/'+'models'):
        os.makedirs('outputs/'+args.exp_name+'/'+'models')
    if not os.path.exists('outputs/'+args.exp_name+'/'+'visualization'):
        os.makedirs('outputs/'+args.exp_name+'/'+'visualization')
    os.system('cp main_partseg.py outputs'+'/'+args.exp_name+'/'+'main_partseg.py.backup')
    os.system('cp model.py outputs' + '/' + args.exp_name + '/' + 'model.py.backup')
    os.system('cp util.py outputs' + '/' + args.exp_name + '/' + 'util.py.backup')
    os.system('cp data.py outputs' + '/' + args.exp_name + '/' + 'data.py.backup')


def train(args, io):
    amp = True
    scaler = GradScaler(enabled=amp)

    # ===================== 数据加载 =====================
    with open(os.path.join("..", "config.txt"), "r", encoding="utf-8") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    root = config["data_root"]

    train_dataset = ShapeNetPart(root=root, npoints=args.num_points,
                                 split='train', class_choice=args.class_choice)
    train_loader = DataLoader(train_dataset, num_workers=4,
                              batch_size=args.batch_size, shuffle=True,
                              drop_last=len(train_dataset) >= 100)

    test_loader = DataLoader(ShapeNetPart(root=root, npoints=args.num_points,
                                          split='val', class_choice=args.class_choice),
                             num_workers=4, batch_size=args.test_batch_size,
                             shuffle=False, drop_last=False)

    device = torch.device("cuda" if args.cuda else "cpu")
    seg_num_all = train_loader.dataset.seg_num_all

    # ===================== 模型 =====================
    if args.model == 'dgcnn':
        model = DGCNN_partseg(args, seg_num_all).to(device)
    else:
        raise Exception("Not implemented")

    model = nn.DataParallel(model)
    print(f"Using {torch.cuda.device_count()} GPUs")

    # ===================== 优化器 =====================
    if args.use_sgd:
        opt = optim.SGD(model.parameters(), lr=args.lr * 100,
                        momentum=args.momentum, weight_decay=1e-4)
    else:
        opt = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    if args.scheduler == 'cos':
        scheduler = CosineAnnealingLR(opt, args.epochs, eta_min=1e-3)
    elif args.scheduler == 'step':
        scheduler = StepLR(opt, step_size=30, gamma=0.8)

    criterion = cal_loss

    # ===================== 模型选择器 =====================
    # selector = model_util.ModelSelector()
    best_dice = 0.0
    best_epoch = 0

    # ===================== 训练循环 =====================
    for epoch in range(args.epochs):
        print(f"{'=' * 60}")
        print(f"Epoch {epoch + 1}/{args.epochs}")

        # ---------------------- 训练 ----------------------
        model.train()
        total_loss = 0
        total_dice = 0
        total_iou = 0
        total_samples = 0

        pbar=tqdm(train_loader, desc="Training", ncols=120)
        # _为raw_points
        for _, data, label, seg in pbar:
            label_one_hot = np.zeros((label.shape[0], 16))
            for idx in range(label.shape[0]):
                label_one_hot[idx, label[idx]] = 1
            label_one_hot = torch.from_numpy(label_one_hot.astype(np.float32))
            data, label_one_hot, seg = data.to(device), label_one_hot.to(device), seg.to(device)
            data = data.permute(0, 2, 1)
            opt.zero_grad()

            with autocast('cuda', enabled=amp):
                seg_pred, idx_flat = model(data, label_one_hot)
                seg_pred = seg_pred.permute(0, 2, 1).contiguous()
                loss = criterion(seg_pred.reshape(-1, seg_num_all), seg.reshape(-1).long())

                # # 可选：添加边界损失和解剖先验损失
                # B, N, k = idx_flat.view(batch_size, -1, 20).shape
                # knn_idx = idx_flat.view(B, N, k)
                # loss_bound = get_local_boundary_loss(seg_pred, knn_idx, seg) * 0.3
                # loss = loss + loss_bound


            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            with torch.no_grad():
                pred = seg_pred.max(dim=2)[1]
                dice = metric.calculate_dice(pred.cpu().numpy(), seg.cpu().numpy())
                iou = metric.calculate_iou(pred.cpu().numpy(), seg.cpu().numpy())

            total_loss += loss.item() * data.size(0)
            total_dice += dice * data.size(0)
            total_iou += iou * data.size(0)
            total_samples += data.size(0)

            pbar.set_postfix({
                'Loss': f'{total_loss / total_samples:.4f}',
                'Dice': f'{total_dice / total_samples:.4f}',
                'IoU': f'{total_iou / total_samples:.4f}'
            })

        if args.scheduler == 'cos':
            scheduler.step()
        elif args.scheduler == 'step':
            if opt.param_groups[0]['lr'] > 1e-5:
                scheduler.step()

        train_loss_avg = total_loss / total_samples
        train_dice_avg = total_dice / total_samples
        train_iou_avg = total_iou / total_samples
        io.cprint(f"Train Epoch {epoch}: Loss={train_loss_avg:.6f}, Dice={train_dice_avg:.4f}, IoU={train_iou_avg:.4f}")

        # ---------------------- 验证 ----------------------
        if (epoch + 1) % args.val_interval == 0 or epoch == args.epochs - 1:
            model.eval()
            all_accs = []
            all_dices = []
            all_sensitivities = []
            all_precisions = []
            all_ious = []
            all_asds = []
            all_hd95s = []
            all_boundary_precisions = []

            with torch.no_grad():
                for data_raw, data, label, seg in test_loader:
                    label_one_hot = np.zeros((label.shape[0], 16))
                    for idx in range(label.shape[0]):
                        label_one_hot[idx, label[idx]] = 1
                    label_one_hot = torch.from_numpy(label_one_hot.astype(np.float32))
                    data, label_one_hot, seg = data.to(device), label_one_hot.to(device), seg.to(device)

                    data = data.permute(0, 2, 1)

                    # dgcnn 需要 B,3,N 把XYZ当通道
                    seg_pred, _ = model(data, label_one_hot)
                    seg_pred = seg_pred.permute(0, 2, 1).contiguous()
                    pred = seg_pred.max(dim=2)[1]

                    seg_pred_np = pred.cpu().numpy()
                    target_np = seg.cpu().numpy()

                    # 无需操作
                    xyz_raw = data_raw

                    acc_batch, prec_batch, sens_batch, dice_batch, hd_batch, asd_batch, iou_batch = \
                        metric.evaluate_avg_segmentation_with_batch(
                            xyz_raw, seg_pred_np, target_np, target_class=0, num_cls=2)

                    all_accs.append(acc_batch)
                    all_dices.append(dice_batch)
                    all_sensitivities.append(sens_batch)
                    all_precisions.append(prec_batch)
                    all_ious.append(iou_batch)
                    all_asds.append(asd_batch)
                    all_hd95s.append(hd_batch)

            metrics_avg = {
                'dice': np.mean(all_dices),
                'sensitivity': np.mean(all_sensitivities),
                'precision': np.mean(all_precisions),
                'iou': np.mean(all_ious),
                'asd_mm': np.mean(all_asds),
                'hd95_mm': np.mean(all_hd95s),
                'boundary_precision': np.mean(all_boundary_precisions) if all_boundary_precisions else 0.0
            }

            io.cprint(f"\nValidation Epoch {epoch}:")
            io.cprint("  " + "-" * 65)
            io.cprint(f"  {'Metric':<15} | {'Value':<10} | {'Metric':<15} | {'Value':<10}")
            io.cprint("  " + "-" * 65)
            io.cprint(f"  {'Dice':<15} | {metrics_avg['dice']:.4f}    | {'Sensitivity':<15} | {metrics_avg['sensitivity']:.4f}")
            io.cprint(f"  {'Precision':<15} | {metrics_avg['precision']:.4f}    | {'IoU':<15} | {metrics_avg['iou']:.4f}")
            io.cprint(f"  {'HD95':<15} | {metrics_avg['hd95_mm']:.4f}mm  | {'ASD':<15} | {metrics_avg['asd_mm']:.4f}mm")
            io.cprint("  " + "-" * 65)

            # ================================================================
            # 【策略 A：当前使用 - Dice 最优保存】
            # ================================================================
            if metrics_avg['dice'] > best_dice:
                best_dice = metrics_avg['dice']
                best_epoch = epoch + 1
                torch.save({
                    'epoch': best_epoch,
                    'dice': best_dice,
                    'asd': metrics_avg['asd_mm'],
                    'hd95': metrics_avg['hd95_mm'],
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': opt.state_dict(),
                }, 'best_model.pth')
                print(f'✅ BEST MODEL SAVED | Epoch {best_epoch} | Dice {best_dice:.4f}')

            # ================================================================
            # 【策略 B：备用 - ModelSelector】
            # 下次使用：打开上方 selector 注释 + 取消本段注释 + 注释策略A
            # ================================================================
            # is_best = selector.step(metrics_avg, model, opt, epoch,
            #                         save_name=f'outputs/{args.exp_name}/models/best_model_epoch_{epoch}.pth')
            # if is_best:
            #     io.cprint(f"  ✅ New best model saved!")
            #     best_epoch = epoch

    io.cprint(f"\n{'=' * 60}")
    io.cprint(f"Training finished!")
    io.cprint(f"Best epoch: {best_epoch}")
    io.cprint(f"Best Dice: {best_dice:.4f}")
    io.cprint(f"{'=' * 60}")


def test(args, io):
    import yaml
    from custom.metric import evaluate_avg_segmentation_with_batch

    with open(os.path.join(".", "config.txt"), "r", encoding="utf-8") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    root = config["data_root"]

    test_loader = DataLoader(
        ShapeNetPart(root=root, npoints=args.num_points, split='test', class_choice=args.class_choice),
        num_workers=0, batch_size=args.test_batch_size, shuffle=False, drop_last=False)

    device = torch.device("cuda" if args.cuda else "cpu")
    seg_num_all = test_loader.dataset.seg_num_all

    if args.model == 'dgcnn':
        model = DGCNN_partseg(args, seg_num_all).to(device)
    else:
        raise Exception("Not implemented")

    model = nn.DataParallel(model)
    ckpt = torch.load(args.model_path, map_location=device,weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    all_accs = []
    all_dices = []
    all_sensitivities = []
    all_precisions = []
    all_ious = []
    all_hd95s = []
    all_asds = []
    all_boundary_precisions = []
    shape_ious = {cat: [] for cat in seg_classes.keys()}

    print(f"Testing on {len(test_loader)} batches...")

    with torch.no_grad():
        for data_raw, data, label, seg in test_loader:
            label_one_hot = np.zeros((label.shape[0], 16))
            for idx in range(label.shape[0]):
                label_one_hot[idx, label[idx]] = 1
            label_one_hot = torch.from_numpy(label_one_hot.astype(np.float32))
            data, label_one_hot, seg = data.to(device), label_one_hot.to(device), seg.to(device)

            data = data.permute(0, 2, 1)

            # dgcnn 需要 B,3,N 把XYZ当通道
            seg_pred, _ = model(data, label_one_hot)
            seg_pred = seg_pred.permute(0, 2, 1).contiguous()
            pred = seg_pred.max(dim=2)[1]

            seg_pred_np = pred.cpu().numpy()
            target_np = seg.cpu().numpy()

            # 无需操作
            xyz_raw = data_raw

            acc_batch, prec_batch, sens_batch, dice_batch, hd_batch, asd_batch, iou_batch = \
                metric.evaluate_avg_segmentation_with_batch(
                    xyz_raw, seg_pred_np, target_np, target_class=0, num_cls=2)

            all_accs.append(acc_batch)
            all_dices.append(dice_batch)
            all_sensitivities.append(sens_batch)
            all_precisions.append(prec_batch)
            all_ious.append(iou_batch)
            all_asds.append(asd_batch)
            all_hd95s.append(hd_batch)

        metrics_avg = {
            'dice': np.mean(all_dices),
            'sensitivity': np.mean(all_sensitivities),
            'precision': np.mean(all_precisions),
            'iou': np.mean(all_ious),
            'asd_mm': np.mean(all_asds),
            'hd95_mm': np.mean(all_hd95s),
            'boundary_precision': np.mean(all_boundary_precisions) if all_boundary_precisions else 0.0
        }

        io.cprint("  " + "-" * 65)
        io.cprint(f"  {'Metric':<15} | {'Value':<10} | {'Metric':<15} | {'Value':<10}")
        io.cprint("  " + "-" * 65)
        io.cprint(
            f"  {'Dice':<15} | {metrics_avg['dice']:.4f}    | {'Sensitivity':<15} | {metrics_avg['sensitivity']:.4f}")
        io.cprint(f"  {'Precision':<15} | {metrics_avg['precision']:.4f}    | {'IoU':<15} | {metrics_avg['iou']:.4f}")
        io.cprint(f"  {'HD95':<15} | {metrics_avg['hd95_mm']:.4f}mm  | {'ASD':<15} | {metrics_avg['asd_mm']:.4f}mm")
        io.cprint("  " + "-" * 65)


def get_args():
    parser = argparse.ArgumentParser(description='Point Cloud Part Segmentation')
    parser.add_argument('--exp_name', type=str, default='exp', metavar='N')
    parser.add_argument('--model', type=str, default='dgcnn', choices=['dgcnn'])
    parser.add_argument('--dataset', type=str, default='shapenetpart')
    parser.add_argument('--class_choice', type=str, default='Maxillary')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--test_batch_size', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--use_sgd', type=bool, default=False)
    parser.add_argument('--lr', type=float, default=4e-4)
    parser.add_argument('--momentum', type=float, default=0.5)
    parser.add_argument('--scheduler', type=str, default='step', choices=['cos', 'step'])
    parser.add_argument('--val_interval', type=int, default=1)
    parser.add_argument('--no_cuda', type=bool, default=False)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--eval', action='store_true',default=True)
    parser.add_argument('--num_points', type=int, default=2048)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--emb_dims', type=int, default=1024)
    parser.add_argument('--k', type=int, default=20)
    parser.add_argument('--model_path', type=str, default='./trained/best_model_KAN.pth')
    parser.add_argument('--visu', type=str, default='')
    parser.add_argument('--visu_format', type=str, default='ply')
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    from custom import seed_util
    args = get_args()
    _init_(args)
    io = IOStream('outputs/' + args.exp_name + '/run.log')
    io.cprint(str(args))
    args.cuda = not args.no_cuda and torch.cuda.is_available()
    seed_util.setup_seed(args.seed, args.cuda)

    if args.eval:
        test(args, io)
    else:
        train(args, io)