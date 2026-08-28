import time
import dataset as ds

from data_class import ModelNet40, ShapeNetPart, Cifar10, S3DIS, ModelNet10, Mnist
from transforms_3d import *
import random
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import tensorboardX
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from matplotlib.ticker import MultipleLocator
from torch.nn import DataParallel
from torch.utils.data.dataloader import DataLoader
import dataset.pointfly as pf
import sklearn.metrics as metrics

import plotly.graph_objects as go
import os

import config
import math
import util.meter as meter
import model.PointCNN as PointCNN
from util.recorder import ModelRecorder

# ======================== AMP 混合精度 ========================
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

# ======================== 基础配置 ========================
seg_classes = {'Maxillary_central_incisor': [0, 1]}
seg_label_to_cat = {0: 0, 1: 1}
root = 'E:/seg_maxillary_data/shapenet'
global_step = 0


# ======================== 训练主函数 ========================
def train_process():
    global global_step
    summary_writer = tensorboardX.SummaryWriter(log_dir=config.result_sub_folder)

    # 多数据集适配
    if config.dataset == "ShapeNetParts":
        train_set = ShapeNetPart(root=root, split='train')
        valid_set = ShapeNetPart(root=root, split='val')
    elif config.dataset == "S3DIS":
        train_set = S3DIS(split='train')
        valid_set = S3DIS(split='val')
    elif config.dataset == "ModelNet40":
        train_set = ModelNet40(partition='train')
        valid_set = ModelNet40(partition='test')
    elif config.dataset == "ModelNet10":
        train_set = ModelNet10(partition='train')
        valid_set = ModelNet10(partition='test')
    else:
        raise NotImplementedError(f"Dataset {config.dataset} not supported.")

    train_loader = DataLoader(train_set, batch_size=config.train.batch_size, shuffle=True,
                              num_workers=config.num_workers, drop_last=True)
    valid_loader = DataLoader(valid_set, batch_size=config.validation.batch_size, shuffle=False,
                              num_workers=config.num_workers, drop_last=False)

    net = create_model(config.base_model).to(config.device)

    if config.train.optimizer == 'ADAM':
        optimizer = optim.Adam(net.parameters(), lr=config.train.learning_rate_base,
                               eps=config.train.epsilon, weight_decay=config.train.weight_decay)
    else:
        optimizer = optim.SGD(net.parameters(), lr=config.train.learning_rate_base, momentum=config.train.momentum)

    if torch.cuda.device_count() > 1:
        net = DataParallel(net)

    model_recorder = ModelRecorder(config.ckpt_file, optimizer, summary_writer=summary_writer)
    start_epoch = 0
    if config.train.resume:
        start_epoch = model_recorder.resume(net.module if hasattr(net, 'module') else net, optimizer)

    criterion = nn.CrossEntropyLoss()

    for epoch in range(start_epoch, config.train.num_epochs):
        if config.task == "seg":
            train_loss, train_acc, train_avg_acc, train_iou, train_dice, train_asd, train_hd95 = train_epoch(
                train_loader, net, criterion, optimizer, epoch)
            summary_writer.add_scalar('Train/loss', train_loss, epoch)
            summary_writer.add_scalar('Train/iou', train_iou, epoch)
            summary_writer.add_scalar('Train/dice', train_dice, epoch)
            summary_writer.add_scalar('Train/asd', train_asd, epoch)
            summary_writer.add_scalar('Train/hd95', train_hd95, epoch)
        else:
            train_loss, train_acc = train_epoch(train_loader, net, criterion, optimizer, epoch)

        if epoch % config.validation.step_val == 0 or epoch == config.train.num_epochs - 1:
            with torch.no_grad():
                if config.task == "seg":
                    val_loss, val_acc, val_avg_acc, val_iou, val_dice, val_asd, val_hd95 = evaluate(valid_loader, net)
                    summary_writer.add_scalar('Val/loss', val_loss, epoch)
                    summary_writer.add_scalar('Val/iou', val_iou, epoch)
                    summary_writer.add_scalar('Val/dice', val_dice, epoch)
                    summary_writer.add_scalar('Val/asd', val_asd, epoch)
                    summary_writer.add_scalar('Val/hd95', val_hd95, epoch)

            model_recorder.add(epoch, net, {'acc': val_iou})

    print('Train finished')


# ======================== Train Epoch ========================
def train_epoch(data_loader, net, criterion, optimizer, epoch):
    global global_step
    net.train()
    loss_meter = meter.AverageValueMeter()
    acc_meter = meter.ClassErrorMeter(topk=[1], accuracy=True)

    iou_meter = meter.AverageValueMeter()
    dice_meter = meter.AverageValueMeter()
    asd_meter = meter.AverageValueMeter()
    hd95_meter = meter.AverageValueMeter()
    avg_acc_meter = meter.AverageValueMeter()

    lr = config.train.learning_rate_base * (config.train.decay_rate ** (global_step // config.train.decay_steps))
    lr = max(lr, config.train.learning_rate_min)
    for g in optimizer.param_groups:
        g['lr'] = lr

    for i, sample in enumerate(data_loader):

        batch_data_full = sample[0].clone()
        batch_labels = sample[1]
        data_num = sample[2]

        shape = batch_data_full.shape
        indices = pf.get_indices(shape[0], config.dataset_setting["sample_num"], data_num)
        indices = indices.reshape(-1, 2)
        indices = indices[:, 0] * shape[1] + indices[:, 1]
        indices = indices.long()

        pts_sampled = batch_data_full.view(-1, shape[-1])[indices].view(shape[0], config.dataset_setting["sample_num"],
                                                                        -1)
        labels_sampled = batch_labels.view(-1, 1)[indices].view(shape[0], config.dataset_setting["sample_num"])

        xforms, _ = pf.get_xforms(config.train.batch_size,
                                  config.dataset_setting["rotation_range"],
                                  config.dataset_setting["scaling_range"],
                                  config.dataset_setting["rotation_order"])

        points = pts_sampled[..., :3]
        aug_points = pf.augment(points, xforms, config.dataset_setting["jitter"])

        if pts_sampled.shape[-1] > 3:
            model_input = torch.cat([aug_points, pts_sampled[..., 3:]], dim=-1)
        else:
            model_input = aug_points

        model_input = model_input.cuda()
        labels_sampled = labels_sampled.cuda()

        # ======================== AMP 前向 ========================
        optimizer.zero_grad()
        with autocast():
            out = net(model_input)
            pred = out.max(2)[1]
            loss = criterion(out.reshape(-1, out.shape[-1]), labels_sampled.reshape(-1))

        # ======================== AMP 反传 ========================
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # 指标占位（你从 tools 导入即可）
        coords_gt = pts_sampled[..., :3].detach().cpu()
        pred_np = pred.detach().cpu().numpy()
        gt_np = labels_sampled.detach().cpu().numpy()

        loss_meter.add(loss.item())
        acc_meter.add(out.reshape(-1, out.shape[-1]).detach(), labels_sampled.reshape(-1).detach())
        avg_acc_meter.add(metrics.balanced_accuracy_score(gt_np.reshape(-1), pred_np.reshape(-1)))

        iou_meter.add(np.mean(calculate_shape_IoU(pred_np, gt_np, None)))
        dice_meter.add(calculate_dice(pred_np, gt_np))
        asd_meter.add(calculate_single_asd(pred, labels_sampled, coords_gt))
        hd95_meter.add(calculate_hd95(coords_gt, pred_np, gt_np))

        global_step += 1

    return (loss_meter.value()[0], acc_meter.value(1), avg_acc_meter.value()[0], iou_meter.value()[0],
            dice_meter.value()[0], asd_meter.value()[0], hd95_meter.value()[0])


# ======================== Evaluate ========================
def evaluate(data_loader, net):
    net.eval()
    criterion = nn.CrossEntropyLoss()
    loss_meter = meter.AverageValueMeter()
    acc_meter = meter.ClassErrorMeter(topk=[1], accuracy=True)

    iou_meter = meter.AverageValueMeter()
    dice_meter = meter.AverageValueMeter()
    asd_meter = meter.AverageValueMeter()
    hd95_meter = meter.AverageValueMeter()
    avg_acc_meter = meter.AverageValueMeter()

    with torch.no_grad():
        for sample in data_loader:
            batch_data_full = sample[0].clone()
            batch_labels = sample[1]
            data_num = sample[2]

            shape = batch_data_full.shape
            indices = pf.get_indices(shape[0], config.dataset_setting["sample_num"], data_num)
            indices = indices.reshape(-1, 2)
            indices = indices[:, 0] * shape[1] + indices[:, 1]
            indices = indices.long()

            pts_sampled = batch_data_full.view(-1, shape[-1])[indices].view(shape[0],
                                                                            config.dataset_setting["sample_num"], -1)
            labels_sampled = batch_labels.view(-1, 1)[indices].view(shape[0], config.dataset_setting["sample_num"])

            model_input = pts_sampled.cuda()
            labels_sampled = labels_sampled.cuda()

            with autocast():
                out = net(model_input)
                pred = out.max(2)[1]
                loss = criterion(out.reshape(-1, out.shape[-1]), labels_sampled.reshape(-1))

            coords_gt = pts_sampled[..., :3].detach().cpu()
            pred_np = pred.detach().cpu().numpy()
            gt_np = labels_sampled.detach().cpu().numpy()

            loss_meter.add(loss.item())
            acc_meter.add(out.reshape(-1, out.shape[-1]).detach(), labels_sampled.reshape(-1).detach())
            avg_acc_meter.add(metrics.balanced_accuracy_score(gt_np.reshape(-1), pred_np.reshape(-1)))

            iou_meter.add(np.mean(calculate_shape_IoU(pred_np, gt_np, None)))
            dice_meter.add(calculate_dice(pred_np, gt_np))
            asd_meter.add(calculate_single_asd(pred, labels_sampled, coords_gt))
            hd95_meter.add(calculate_hd95(coords_gt, pred_np, gt_np))

    return (loss_meter.value()[0], acc_meter.value(1), avg_acc_meter.value()[0], iou_meter.value()[0],
            dice_meter.value()[0], asd_meter.value()[0], hd95_meter.value()[0])


# ======================== 工具 ========================
def calculate_shape_IoU(pred_np, seg_np, class_choice):
    ious = []
    for s in range(seg_np.shape[0]):
        parts = np.unique(seg_np[s])
        part_ious = []
        for p in parts:
            I = np.sum((pred_np[s] == p) & (seg_np[s] == p))
            U = np.sum((pred_np[s] == p) | (seg_np[s] == p))
            iou = I / U if U != 0 else 1
            part_ious.append(iou)
        ious.append(np.mean(part_ious))
    return ious


def create_model(base_model, ckpt_file=None):
    if base_model == 'shapenet_x8_2048_fps':
        net = PointCNN.shapenet_x8_2048_fps(2)
    elif base_model == 's3dis_x8_2048_fps':
        net = PointCNN.s3dis_x8_2048_fps()
    elif base_model == 'modelnet_x3_l4':
        net = PointCNN.modelnet_x3_l4()
    else:
        raise NotImplementedError()
    if ckpt_file:
        ModelRecorder.resume_model(net, ckpt_file)
    return net


# ======================== MAIN ========================
def main():
    config.init_env()
    if config.process == "TRAIN":
        train_process()


if __name__ == '__main__':
    main()