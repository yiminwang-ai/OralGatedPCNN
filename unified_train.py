#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Unified Train/Val/Test Pipeline for:
PartSeg: DGCNN / PointCNN / PointNet++ / PCT(PointTransformer)
Author: Yimin Wang | Dental Gradient
Time: 2026.8
E-mail: wangyimin80@outlook.com
"""
# Place at the very beginning of the script, before all imports


from __future__ import print_function

import os
import argparse
import sys
import platform
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from tqdm import tqdm
import numpy as np
import yaml
from torch.amp import autocast, GradScaler
from torch.utils.data import DataLoader
import random
from custom import helper, loss_func, metric, seed_util
from data import ShapeNetPart

# Import four models
from dgcnn.model import DGCNN_partseg
from PointCNN.model import PointCNN
from Pointnet_Pointnet2.models import pointnet2_part_seg_ssg
from Point_Transformers.models.Hengshuang.model import PointTransformerSeg


os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
# ===================== Global fixed configuration =====================
seg_classes = {'Maxillary': [0, 1]}
seg_label_to_cat = {}
for cat in seg_classes.keys():
    for label in seg_classes[cat]:
        seg_label_to_cat[label] = cat

# num_workers>0 will create multiple worker subprocesses to load data in parallel
# The main process executes setup_seed to fix random seeds, but forked child processes do not inherit the main process's random state
# Each worker independently initializes random/numpy generators, defaulting to system entropy
# This causes randomness in data augmentation and sample loading, leading to fluctuations in metrics between two experiments
def worker_init_fn(worker_id):
    # Keep consistent with your fixed seed 42
    seed = 42
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)


def _init(args):
    if not os.path.exists('outputs'):
        os.makedirs('outputs')
    exp_path = os.path.join('outputs', args.exp_name)
    if not os.path.exists(exp_path):
        os.makedirs(exp_path)
    models_dir = os.path.join(exp_path, 'models')
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
    # Windows has no cp, skip source code backup
    if platform.system() != "Windows":
        os.system(f'cp {__file__} {exp_path}/{os.path.basename(__file__)}.backup')


def to_categorical(y, num_classes):
    """Convert class labels to one-hot"""
    new_y = torch.eye(num_classes)[y.cpu().numpy(), ]
    return new_y.to(y.device)


# ===================== Main training logic =====================
def train(args, io):
    amp = True
    scaler = GradScaler('cuda',enabled=amp)
    # Read dataset path
    with open(os.path.join(".", "config.txt"), "r", encoding="utf-8") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    root = config["data_root"]

    train_set = ShapeNetPart(
        root=root, npoints=args.num_points, split='train',
        class_choice=args.class_choice, augment=args.augment
    )
    val_set = ShapeNetPart(
        root=root, npoints=args.num_points, split='val',
        class_choice=args.class_choice
    )
    # Windows worker adaptation
    worker_num = 4 if platform.system() != "Windows" else 0
    train_loader = DataLoader(train_set, batch_size=args.train_batch_size, shuffle=True,
            num_workers=worker_num, drop_last=True,worker_init_fn=worker_init_fn,
                              persistent_workers=True)
    val_loader = DataLoader(val_set, batch_size=args.val_batch_size, shuffle=False,
            num_workers=worker_num,worker_init_fn=worker_init_fn,
                            persistent_workers=True)

    device = torch.device("cuda" if args.cuda else "cpu")

    # This means with oral category=1, output 2-class parts, determining the last convolution layer; also related to loss computation
    seg_num = args.num_part

    # Model initialization
    if args.model == "dgcnn":
        model = DGCNN_partseg(args, num_cls=args.num_class,seg_num_all=seg_num).to(device)
    elif args.model == "pcnn":
        # Automatically generate setting from args, no parameter duplication
        pcnn_setting = PointCNN.build_pcnn_setting(args)
        model = PointCNN.PointCNN(setting=pcnn_setting).to(device)
    elif args.model == "pointnet2":
        model = pointnet2_part_seg_ssg.get_model(num_classes=args.num_class,num_part=seg_num,
                                                 normal_channel=False).to(device)
    elif args.model == "pct":
        model = PointTransformerSeg(args).to(device)
    else:
        raise Exception("Unsupported model")
    io.cprint(f"Train start | Model:{args.model} | GPU count:{torch.cuda.device_count()}")

    # Optimizer and learning rate scheduler
    if args.use_sgd:
        opt = optim.SGD(model.parameters(), lr=args.lr * 100, momentum=args.momentum, weight_decay=1e-4)
    else:
        opt = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    if args.scheduler == "cos":
        scheduler = CosineAnnealingLR(opt, args.epochs, eta_min=1e-3)
    elif args.scheduler == "step":
        scheduler = StepLR(opt, step_size=args.step_size, gamma=0.8)

    criterion = loss_func.cal_loss
    # Fully initialize all best metrics
    best_dice, best_epoch, best_asd, best_hd95 = 0., 0, 999.9, 999.9
    best_acc = best_prec = best_sens = best_spec = best_bd_prec = best_iou = 0.0

    for epoch in range(args.epochs):
        print(f"\n{'=' * 60}")
        io.cprint(f"📌 Epoch {epoch + 1}/{args.epochs} | {args.model}")
        model.train()
        total_loss, total_acc, total_dice, total_samples = 0., 0., 0., 0

        # tqdm forces stderr output to prevent logs from disturbing progress bar
        pbar_train = tqdm(train_loader, desc="[Train]", ncols=110, file=sys.stderr)
        for raw_points, points, seg, cls in pbar_train:
            B, N, C = points.shape

            # DataLoader already returns tensors, only move to GPU
            points = points.cuda()
            seg = seg.long().cuda()
            cls = cls.long().cuda()

            # num_cls only does one thing: generate label_one_hot
            label_one_hot = to_categorical(y=cls, num_classes=args.num_class)
            opt.zero_grad()
            with autocast('cuda',enabled=amp):
                pred_logit = None
                if args.model == "pct":
                    pred_logit = model(points)
                elif args.model == "dgcnn":
                    pts_t = points.transpose(2, 1).contiguous()
                    pred_logit, idx_flat = model(pts_t, label_one_hot)
                    pred_logit = pred_logit.permute(0, 2, 1).contiguous()
                elif args.model == "pointnet2":
                    pts_t = points.transpose(2, 1).contiguous()
                    pred_logit, _ = model(pts_t, label_one_hot)
                elif args.model == "pcnn":
                    pred_logit, knn_idx = model(points, label_one_hot)
                else:
                    raise NotImplementedError("not support this model")

                # # pred_logit [8,2048,1]
                loss = criterion(pred_logit.contiguous().view(-1, seg_num), seg.contiguous().view(-1))

                # # 1. Initialize total composite loss (all modules enabled, corresponding to full innovation model)
                # oral_criterion = loss_func.OralHardPalateTotalLoss(
                #     use_smoothing=True,
                #     use_boundary=True,
                #     use_anatomical=True,
                #     base_weight=1.0,
                #     boundary_weight=0.1,
                #     anatomical_weight=0.1
                # )
                #
                # # 2. Compute loss
                # loss, loss_dict = oral_criterion(pred_logit.contiguous(),
                #                                  seg.contiguous(), knn_idx=knn_idx, pts=points)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            # Training metric computation
            with torch.no_grad():
                pred = pred_logit.max(dim=-1)[1]
                res = metric.evaluate_avg_segmentation_with_batch(
                    raw_points.cpu().numpy(), pred.cpu().numpy(), seg.cpu().numpy(),
                    num_cls=2, target_class=0, metric_list=["acc", "dice"]
                )
                acc = res['acc']
                dice = res['dice']
                total_samples += B
                # Critical fix: accumulate batch-weighted metrics
                #total_loss_dict=[(k,v* B) for k,v in loss_dict]
                total_loss += loss.item() * B
                total_acc += acc * B
                total_dice += dice * B

                pbar_train.set_postfix({
                    "Loss": f"{loss:.4f}",
                    "Acc": f"{acc:.4f}",
                    "Dice": f"{dice:.4f}"
                })
        scheduler.step()
        # Training set average metrics
        tr_loss = total_loss / total_samples
        tr_acc = total_acc / total_samples
        tr_dice = total_dice / total_samples
        io.cprint(f"[Train] Loss:{tr_loss:.4f} | Acc:{tr_acc:.4f} | Dice:{tr_dice:.4f}")

        # Validation phase
        val_iou = 0.0
        if (epoch + 1) % args.val_interval == 0 or epoch == args.epochs - 1:
            model.eval()
            acc_list, prec_list, sens_list = [], [], []
            spec_list, dice_list, iou_list, asd_list, hd95_list, bnd_prec_list = [], [], [], [], [], []
            pbar_val = tqdm(val_loader, desc="[Val]", ncols=110)
            with torch.no_grad():
                for raw_points, points, seg, cls in pbar_val:
                    bs = points.shape[0]
                    # DataLoader already returns tensors, only move to GPU
                    points = points.cuda()
                    seg = seg.long().cuda()
                    cls = cls.long().cuda()

                    label_one_hot = to_categorical(y=cls, num_classes=args.num_class)

                    pred_logit = None
                    if args.model == "pct":
                        pred_logit = model(points)
                    elif args.model == "dgcnn":
                        pts_t = points.transpose(2, 1).contiguous()
                        pred_logit, idx_flat = model(pts_t, label_one_hot)
                        pred_logit = pred_logit.permute(0, 2, 1).contiguous()
                    elif args.model == "pointnet2":
                        pts_t = points.transpose(2, 1)
                        pred_logit, _ = model(pts_t, label_one_hot)
                    elif args.model == "pcnn":
                        pred_logit, _ = model(points, label_one_hot)
                    else:
                        raise NotImplementedError("not support this model")

                    pred = pred_logit.max(dim=-1)[1]
                    all_metric_keys = [
                        "acc", "precision", "sensitivity", "specificity",
                        "dice", "hd95", "asd", "iou", "boundary_precision"
                    ]
                    res = metric.evaluate_avg_segmentation_with_batch(
                        raw_points.cpu().numpy(), pred.cpu().numpy(), seg.cpu().numpy(),
                        num_cls=2, target_class=0, metric_list=all_metric_keys
                    )
                    acc_list.append(res['acc'])
                    prec_list.append(res['precision'])
                    sens_list.append(res['sensitivity'])
                    spec_list.append(res['specificity'])
                    dice_list.append(res['dice'])
                    iou_list.append(res['iou'])
                    asd_list.append(res['asd'])
                    hd95_list.append(res['hd95'])
                    bnd_prec_list.append(res['boundary_precision'])
            # Validation summary
            val_acc = np.mean(acc_list)
            val_prec = np.mean(prec_list)
            val_sens = np.mean(sens_list)
            val_spec = np.mean(spec_list)
            val_dice = np.mean(dice_list)
            val_iou = np.mean(iou_list)
            val_asd = np.mean(asd_list)
            val_hd95 = np.mean(hd95_list)
            val_bd_prec = np.mean(bnd_prec_list)

            io.cprint(
                f"[Val] ACC:{val_acc:.4f} | Prec:{val_prec:.4f} | Sens:{val_sens:.4f} | Spec:{val_spec:.4f} "
                f"| BoundPrec:{val_bd_prec:.4f} | Dice:{val_dice:.4f} | IoU:{val_iou:.4f} | ASD:{val_asd:.4f} | HD95:{val_hd95:.4f}"
            )

            # Best weight saving
            if val_dice > best_dice:
                best_dice = val_dice
                best_epoch = epoch + 1
                best_acc = val_acc
                best_prec = val_prec
                best_sens = val_sens
                best_spec = val_spec
                best_bd_prec = val_bd_prec
                best_asd = val_asd
                best_hd95 = val_hd95
                best_iou = val_iou

                save_ckpt = {
                    "epoch": best_epoch,
                    "acc": best_acc,
                    "prec": best_prec,
                    "sens": best_sens,
                    "spec": best_spec,
                    "bound_prec": best_bd_prec,
                    "dice": best_dice,
                    "iou": best_iou,
                    "asd": best_asd,
                    "hd95": best_hd95,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": opt.state_dict()
                }
                model_save_dir = os.path.join("outputs", args.exp_name, "models")
                torch.save(save_ckpt, os.path.join(model_save_dir, "best_model.pth"))
                io.cprint(
                    f"✅ BEST CKPT Saved | Epoch {best_epoch} "
                    f"ACC:{best_acc:.4f} Prec:{best_prec:.4f} Sens:{best_sens:.4f} Spec:{best_spec:.4f} BoundPrec:{best_bd_prec:.4f} "
                    f"Dice:{best_dice:.4f} IoU:{best_iou:.4f} ASD:{best_asd:.4f} HD95:{best_hd95:.4f}"
                )
        # Global best record, using best_iou to avoid undefined variable
        io.cprint(
            f"🏆 BEST RECORD -> Epoch {best_epoch} "
            f"ACC:{best_acc:.4f} Prec:{best_prec:.4f} Sens:{best_sens:.4f} Spec:{best_spec:.4f} BoundPrec:{best_bd_prec:.4f} "
            f"Dice:{best_dice:.4f} IoU:{best_iou:.4f} ASD:{best_asd:.4f} HD95:{best_hd95:.4f}"
        )


# ===================== Complete test function (fine-tuned, aligned with val logic, bug fixes, unified specifications) =====================
def test(args, io):
    with open(os.path.join(".", "config.txt"), "r", encoding="utf-8") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    root = config["data_root"]
    test_set = ShapeNetPart(root=root, npoints=args.num_points, split='test', class_choice=args.class_choice)
    # Windows worker compatibility, consistent with train/val
    worker_num = 4 if platform.system() != "Windows" else 0
    test_loader = DataLoader(test_set, batch_size=args.test_batch_size, shuffle=False,
        num_workers=worker_num,worker_init_fn=worker_init_fn,persistent_workers=True)
    device = torch.device("cuda" if args.cuda else "cpu")
    seg_num = args.num_part

    # Model initialization, fully aligned with training branch
    model = None
    if args.model == "dgcnn":
        model = DGCNN_partseg(args, num_cls=args.num_class,seg_num_all=seg_num).to(device)
    elif args.model == "pcnn":
        # Automatically generate setting from args, no parameter duplication
        pcnn_setting = PointCNN.build_pcnn_setting(args)
        model = PointCNN.PointCNN(setting=pcnn_setting).to(device)
    elif args.model == "pointnet2":
        model = pointnet2_part_seg_ssg.get_model(num_classes=args.num_class, num_part=seg_num,
                                                 normal_channel=False).to(device)
    elif args.model == "pct":
        model = PointTransformerSeg(args).to(device)
    else:
        raise Exception("Unsupported model")
    # Load best weights
    ckpt = torch.load(args.model_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    io.cprint(f"Test start | Load ckpt from {args.model_path}")

    # Metric lists initialization, fully consistent with val
    acc_list, prec_list, sens_list = [], [], []
    spec_list, dice_list, iou_list, asd_list, hd95_list, bnd_prec_list = [], [], [], [], [], []
    shape_ious = {k: [] for k in seg_label_to_cat.values()}
    all_metric_keys = [
        "acc", "precision", "sensitivity", "specificity",
        "dice", "hd95", "asd", "iou", "boundary_precision"
    ]

    pbar_test = tqdm(test_loader, desc="[Test]", ncols=110, file=sys.stderr)
    with torch.no_grad():
        for raw_points, points, seg, cls in pbar_test:
            bs = points.shape[0]
            # GPU transfer, unified variable names raw_points/points/seg/cls as in val
            points = points.cuda()
            seg = seg.long().cuda()
            cls = cls.long().cuda()

            # one-hot generation uses the training wrapper, remove manual numpy-style writing, unify logic
            label_one_hot = to_categorical(y=cls, num_classes=args.num_class)

            pred_logit = None
            # Forward propagation branches fully synchronized with train/val, fix pct missing permute issue
            if args.model == "pct":
                pred_logit = model(points)
            elif args.model == "dgcnn":
                pts_t = points.transpose(2, 1).contiguous()
                pred_logit, idx_flat = model(pts_t, label_one_hot)
                pred_logit = pred_logit.permute(0, 2, 1).contiguous()
            elif args.model == "pointnet2":
                pts_t = points.transpose(2, 1)
                pred_logit, _ = model(pts_t, label_one_hot)
            elif args.model == "pcnn":
                pred_logit, _ = model(points, label_one_hot)
            else:
                raise NotImplementedError("not support this model")

            # Prediction label extraction, consistent with val
            pred = pred_logit.max(dim=-1)[1]
            # Batch metric computation, input order, target_class=0 fully aligned with val
            res = metric.evaluate_avg_segmentation_with_batch(
                raw_points.cpu().numpy(), pred.cpu().numpy(), seg.cpu().numpy(),
                num_cls=2, target_class=0, metric_list=all_metric_keys
            )
            # Store in lists, one-to-one correspondence with val logic
            acc_list.append(res['acc'])
            prec_list.append(res['precision'])
            sens_list.append(res['sensitivity'])
            spec_list.append(res['specificity'])
            dice_list.append(res['dice'])
            iou_list.append(res['iou'])
            asd_list.append(res['asd'])
            hd95_list.append(res['hd95'])
            bnd_prec_list.append(res['boundary_precision'])

            # Per-sample shape IoU (original logic retained, only variable names aligned)
            pred_np = pred.cpu().numpy()
            target_np = seg.cpu().numpy()
            for idx in range(bs):
                sp, sg = pred_np[idx], target_np[idx]
                cat = seg_label_to_cat[sg[0]]
                part_iou = []
                for l in seg_classes[cat]:
                    inter = np.sum((sg == l) & (sp == l))
                    union = np.sum((sg == l) | (sp == l))
                    if union == 0:
                        part_iou.append(1.0)
                    else:
                        part_iou.append(inter / union)
                shape_ious[cat].append(np.mean(part_iou))

    # Batch metric averages, replicating val computation logic
    test_acc = np.mean(acc_list)
    test_prec = np.mean(prec_list)
    test_sens = np.mean(sens_list)
    test_spec = np.mean(spec_list)
    test_dice = np.mean(dice_list)
    test_iou = np.mean(iou_list)
    test_asd = np.mean(asd_list)
    test_hd95 = np.mean(hd95_list)
    test_bd_prec = np.mean(bnd_prec_list)

    # Category average ShapeIoU
    for k in shape_ious:
        shape_ious[k] = np.mean(shape_ious[k])
    mean_shape_iou = np.mean(list(shape_ious.values()))

    # Print format consistent with val output style
    io.cprint(
        f"[Test] ACC:{test_acc:.4f} | Prec:{test_prec:.4f} | Sens:{test_sens:.4f} | Spec:{test_spec:.4f} "
        f"| BoundPrec:{test_bd_prec:.4f} | Dice:{test_dice:.4f} | IoU:{test_iou:.4f} | ASD:{test_asd:.4f} | HD95:{test_hd95:.4f}"
    )
    res_text = f"""
Test Final Result[{args.model}]:
ACC:{test_acc:.4f} | Prec:{test_prec:.4f} | Sens:{test_sens:.4f} | Spec:{test_spec:.4f} | BoundPrec:{test_bd_prec:.4f}
Dice:{test_dice:.4f} | IoU:{test_iou:.4f} | ASD:{test_asd:.4f}mm | HD95:{test_hd95:.4f}mm
MeanShapeIoU:{mean_shape_iou:.4f}
"""
    io.cprint(res_text)
    # Save test result file
    out_txt = os.path.join(f"outputs/{args.exp_name}", "test_result.txt")
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(res_text)
    return


# ===================== Command line arguments =====================
def get_args():
    parser = argparse.ArgumentParser("Four backbone pointcloud segmentation")
    parser.add_argument("--exp_name", type=str, default="exp_pcnn_compreglo")
    parser.add_argument("--model", type=str, default="pcnn", choices=["dgcnn", "pcnn", "pointnet2", "pct"])
    parser.add_argument("--class_choice", type=str, default="Maxillary")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_class", type=int, default=1)
    parser.add_argument("--num_part", type=int, default=2)
    parser.add_argument("--train_batch_size", type=int, default=8)
    parser.add_argument("--val_batch_size", type=int, default=8)
    parser.add_argument("--test_batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--step_size", type=int, default=30)
    parser.add_argument("--val_interval", type=int, default=1)
    parser.add_argument("--num_points", type=int, default=2048)
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--use_sgd", action="store_true", default=False)
    parser.add_argument("--momentum", type=float, default=0.5)
    parser.add_argument("--scheduler", type=str, default="step", choices=["step", "cos"])
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--emb_dims", type=int, default=1024)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--eval", action="store_true", help="open test mode", default=False)
    parser.add_argument("--model_path", type=str, default="outputs/exp_pcnn_compreglo/models/best_model.pth")
    parser.add_argument("--augment", type=bool, default=False)
    parser.add_argument("--input_dim", type=int, default=3)
    args = parser.parse_args()
    args.cuda = not args.no_cuda and torch.cuda.is_available()
    return args


if __name__ == "__main__":
    args = get_args()
    # Fix random seed
    seed_util.setup_seed(args.seed, args.cuda)
    _init(args)
    io = helper.IOStream(os.path.join("outputs", args.exp_name, "run.log"))
    io.cprint(f"Cmd args:{args}")
    if args.eval:
        test(args, io)
    else:
        train(args, io)