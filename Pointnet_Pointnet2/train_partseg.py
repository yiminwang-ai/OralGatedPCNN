"""
Author: Benny
Date: Nov 2019
Modified for Dental Segmentation with Custom Medical Metrics
"""
import argparse
import os
import torch
import datetime
import logging
import sys
import importlib
import shutil
import provider
import numpy as np
import yaml
from scipy.spatial import KDTree
from typing import List, Optional
from pathlib import Path
from tqdm import tqdm
from data_utils.ShapeNetDataLoader import PartNormalDataset
import custom.metric as metric
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = BASE_DIR
sys.path.append(os.path.join(ROOT_DIR, 'models'))


# ====================== 任务分割类别配置 ======================
seg_classes = {'Maxillary_central_incisor': [0, 1]}
TARGET_CLS = 0  # 前景目标：硬腭/上颌中切牙
num_part = 2
num_classes = 1 #本来16

seg_label_to_cat = {}
for cat in seg_classes.keys():
    for label in seg_classes[cat]:
        seg_label_to_cat[label] = cat


def inplace_relu(m):
    classname = m.__class__.__name__
    if classname.find('ReLU') != -1:
        m.inplace=True

def to_categorical(y, num_classes):
    new_y = torch.eye(num_classes)[y.cpu().data.numpy(),]
    if (y.is_cuda):
        return new_y.cuda()
    return new_y


def parse_args():
    parser = argparse.ArgumentParser('Model')
    parser.add_argument('--model', type=str, default='pointnet2_part_seg_ssg', help='model name')
    parser.add_argument('--batch_size', type=int, default=16, help='batch Size during training')
    parser.add_argument('--epoch', default=150, type=int, help='epoch to run')
    parser.add_argument('--learning_rate', default=4e-4, type=float, help='initial learning rate')
    parser.add_argument('--gpu', type=str, default='0', help='specify GPU devices')
    parser.add_argument('--optimizer', type=str, default='Adam', help='Adam or SGD')
    parser.add_argument('--log_dir', type=str, default=None, help='log path')
    parser.add_argument('--decay_rate', type=float, default=1e-4, help='weight decay')
    parser.add_argument('--npoint', type=int, default=2048, help='point Number')
    parser.add_argument('--normal', action='store_true', default=False, help='use normals')
    parser.add_argument('--step_size', type=int, default=20, help='decay step for lr decay')
    parser.add_argument('--lr_decay', type=float, default=0.5, help='decay rate for lr decay')
    return parser.parse_args()


def main(args):
    def log_string(str):
        logger.info(str)
        print(str)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    '''CREATE DIR'''
    timestr = str(datetime.datetime.now().strftime('%Y-%m-%d_%H-%M'))
    exp_dir = Path('./log/')
    exp_dir.mkdir(exist_ok=True)
    exp_dir = exp_dir.joinpath('part_seg')
    exp_dir.mkdir(exist_ok=True)
    if args.log_dir is None:
        exp_dir = exp_dir.joinpath(timestr)
    else:
        exp_dir = exp_dir.joinpath(args.log_dir)
    exp_dir.mkdir(exist_ok=True)
    checkpoints_dir = exp_dir.joinpath('checkpoints/')
    checkpoints_dir.mkdir(exist_ok=True)
    log_dir = exp_dir.joinpath('logs/')
    log_dir.mkdir(exist_ok=True)

    '''LOG'''
    logger = logging.getLogger("Model")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler = logging.FileHandler('%s/%s.txt' % (log_dir, args.model))
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    log_string('PARAMETER ...')
    log_string(args)

    # 数据加载
    with open(os.path.join("..", "config.txt"), "r", encoding="utf-8") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    root = config["data_root"]

    TRAIN_DATASET = PartNormalDataset(root=root, npoints=args.npoint, split='train', normal_channel=args.normal)
    trainDataLoader = torch.utils.data.DataLoader(TRAIN_DATASET, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    TEST_DATASET = PartNormalDataset(root=root, npoints=args.npoint, split='val', normal_channel=args.normal)
    testDataLoader = torch.utils.data.DataLoader(TEST_DATASET, batch_size=args.batch_size, shuffle=False, num_workers=0)
    log_string("The number of training data is: %d" % len(TRAIN_DATASET))
    log_string("The number of test data is: %d" % len(TEST_DATASET))

    '''MODEL LOADING'''
    MODEL = importlib.import_module(args.model)
    shutil.copy('../Pointnet_Pointnet2/models/%s.py' % args.model, str(exp_dir))
    shutil.copy('../Pointnet_Pointnet2/models/pointnet2_utils.py', str(exp_dir))

    classifier = MODEL.get_model(num_part, normal_channel=args.normal).cuda()
    criterion = MODEL.get_loss().cuda()
    classifier.apply(inplace_relu)

    def weights_init(m):
        classname = m.__class__.__name__
        if classname.find('Conv2d') != -1:
            torch.nn.init.xavier_normal_(m.weight.data)
            torch.nn.init.constant_(m.bias.data, 0.0)
        elif classname.find('Linear') != -1:
            torch.nn.init.xavier_normal_(m.weight.data)
            torch.nn.init.constant_(m.bias.data, 0.0)

    try:
        checkpoint = torch.load(str(exp_dir) + '/checkpoints/best_model.pth')
        start_epoch = checkpoint['epoch']
        classifier.load_state_dict(checkpoint['model_state_dict'])
        log_string('Use pretrain model')
    except:
        log_string('No existing model, starting training from scratch...')
        start_epoch = 0
        classifier = classifier.apply(weights_init)

    if args.optimizer == 'Adam':
        optimizer = torch.optim.Adam(
            classifier.parameters(),
            lr=args.learning_rate,
            betas=(0.9, 0.999),
            eps=1e-08,
            weight_decay=args.decay_rate
        )
    else:
        optimizer = torch.optim.SGD(classifier.parameters(), lr=args.learning_rate, momentum=0.9)

    def bn_momentum_adjust(m, momentum):
        if isinstance(m, torch.nn.BatchNorm2d) or isinstance(m, torch.nn.BatchNorm1d):
            m.momentum = momentum

    LEARNING_RATE_CLIP = 1e-5
    MOMENTUM_ORIGINAL = 0.1
    MOMENTUM_DECCAY = 0.5
    MOMENTUM_DECCAY_STEP = args.step_size

    # 最优指标记录（替换原iou记录，改用Dice作为保存依据）
    best_target_acc = 0.0
    best_dice = 0.0
    best_iou = 0.0
    best_sens = 0.0
    best_prec = 0.0
    global_epoch = 0

    for epoch in range(start_epoch, args.epoch):
        mean_correct = []
        log_string('Epoch %d (%d/%s):' % (global_epoch + 1, epoch + 1, args.epoch))
        '''Adjust learning rate and BN momentum'''
        lr = max(args.learning_rate * (args.lr_decay ** (epoch // args.step_size)), LEARNING_RATE_CLIP)
        log_string('Learning rate:%f' % lr)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        momentum = MOMENTUM_ORIGINAL * (MOMENTUM_DECCAY ** (epoch // MOMENTUM_DECCAY_STEP))
        if momentum < 0.01:
            momentum = 0.01
        print('BN momentum updated to: %f' % momentum)
        classifier = classifier.apply(lambda x: bn_momentum_adjust(x, momentum))
        classifier = classifier.train()

        '''训练epoch（仅保留训练loss、训练点准确率，不使用自定义metric）'''
        for i, (points, label, target) in tqdm(enumerate(trainDataLoader), total=len(trainDataLoader), smoothing=0.9):
            optimizer.zero_grad()
            points_np = points.data.numpy()
            points_np[:, :, 0:3] = provider.random_scale_point_cloud(points_np[:, :, 0:3])
            points_np[:, :, 0:3] = provider.shift_point_cloud(points_np[:, :, 0:3])
            points = torch.Tensor(points_np)
            points, label, target = points.float().cuda(), label.long().cuda(), target.long().cuda()
            points = points.transpose(2, 1)
            categorical=to_categorical(label, num_classes)
            seg_pred, trans_feat = classifier(points, categorical)
            seg_pred = seg_pred.contiguous().view(-1, num_part)
            target_flat = target.view(-1, 1)[:, 0]
            pred_choice = seg_pred.data.max(1)[1]

            correct = pred_choice.eq(target_flat.data).cpu().sum()
            mean_correct.append(correct.item() / (args.batch_size * args.npoint))
            loss = criterion(seg_pred, target_flat, trans_feat)
            loss.backward()
            optimizer.step()

        train_instance_acc = np.mean(mean_correct)
        log_string('Train point accuracy is: %.5f' % train_instance_acc)

        # ====================== 测试阶段：完全替换为自定义metric，删除原所有IoU统计代码 ======================
        with torch.no_grad():
            classifier.eval()
            # 存储整个val集所有batch数据，最后统一批量计算指标
            all_xyz = []
            all_pred = []
            all_gt = []

            for batch_id, (points, label, target) in tqdm(enumerate(testDataLoader), total=len(testDataLoader), smoothing=0.9):
                cur_batch_size, NUM_POINT, _ = points.size()
                points_cuda, label_cuda, target_cuda = points.float().cuda(), label.long().cuda(), target.long().cuda()
                points_trans = points_cuda.transpose(2, 1)
                seg_pred, _ = classifier(points_trans, to_categorical(label_cuda, num_classes))

                # 取出原始点云、预测logits、gt标签
                xyz_batch = points.numpy()  # [B,N,3+C]
                target_batch = target.numpy()  # [B,N]
                pred_logits = seg_pred.cpu().numpy()  # [B,N,num_part]
                pred_batch = np.argmax(pred_logits, axis=-1)  # [B,N]

                all_xyz.append(xyz_batch)
                all_pred.append(pred_batch)
                all_gt.append(target_batch)

            # 拼接全部验证集
            val_xyz = np.concatenate(all_xyz, axis=0)
            val_pred = np.concatenate(all_pred, axis=0)
            val_gt = np.concatenate(all_gt, axis=0)

            acc_batch, prec_batch, sens_batch, dice_batch, hd_batch, asd_batch, iou_batch = \
                metric.evaluate_avg_segmentation_with_batch(
                    xyz_raw, seg_pred_np, target_np, target_class=0, num_cls=2)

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
        io.cprint(
            f"  {'Dice':<15} | {metrics_avg['dice']:.4f}    | {'Sensitivity':<15} | {metrics_avg['sensitivity']:.4f}")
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


if __name__ == '__main__':
    args = parse_args()
    main(args)