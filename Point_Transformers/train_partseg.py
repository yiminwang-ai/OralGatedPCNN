"""
Author: Benny
Date: Nov 2019
Fixed & Cleaned by Assistant
"""
import os
import torch
import yaml

import custom.helper
import provider
import numpy as np
from models.Hengshuang import model
from tqdm import tqdm
from dataset import PartNormalDataset
import hydra
import omegaconf
from custom import helper, metric
from torch.amp import autocast, GradScaler

seg_classes = {'Maxillary_central_incisor': [0, 1]}
seg_label_to_cat = {}
for cat in seg_classes.keys():
    for label in seg_classes[cat]:
        seg_label_to_cat[label] = cat

def inplace_relu(m):
    classname = m.__class__.__name__
    if classname.find('ReLU') != -1:
        m.inplace = True

def to_categorical(y, num_classes):
    new_y = torch.eye(num_classes)[y.cpu().data.numpy(), ]
    if y.is_cuda:
        return new_y.cuda()
    return new_y

@hydra.main(version_base=None, config_path='./config', config_name='partseg')
def main(args):
    omegaconf.OmegaConf.set_struct(args, False)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    with open('../config.txt') as f:
        root_cfg = yaml.load(f.read(), Loader=yaml.FullLoader)
        root = root_cfg['data_root']

    TRAIN_DATASET = PartNormalDataset(root=root, npoints=args.num_points, split='train', normal_channel=args.normal)
    trainDataLoader = torch.utils.data.DataLoader(TRAIN_DATASET, batch_size=args.batch_size, shuffle=True, num_workers=4, drop_last=True)
    TEST_DATASET = PartNormalDataset(root=root, npoints=args.num_points, split='val', normal_channel=args.normal)
    testDataLoader = torch.utils.data.DataLoader(TEST_DATASET, batch_size=args.batch_size, shuffle=False, num_workers=2)

    args.input_dim = 4
    args.num_class = 2
    num_category = 1
    num_part = args.num_class

    classifier = model.PointTransformerSeg(args).cuda()
    criterion = torch.nn.CrossEntropyLoss()

    try:
        checkpoint = torch.load('best_model.pth')
        classifier.load_state_dict(checkpoint['model_state_dict'])
        print('✅ Loaded pretrained model')
    except:
        print('✅ Training from scratch')

    start_epoch = 0

    if args.optimizer == 'Adam':
        optimizer = torch.optim.Adam(
            classifier.parameters(),
            lr=args.learning_rate,
            betas=(0.9, 0.999),
            eps=1e-08,
            weight_decay=args.weight_decay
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

    best_dice = 0.0
    best_epoch = 0
    best_asd = 0.0
    best_hd95 = 0.0

    amp = True
    scaler = GradScaler(enabled=amp)

    for epoch in range(start_epoch, args.epoch):
        mean_correct = []
        lr = max(args.learning_rate * (args.lr_decay ** (epoch // args.step_size)), LEARNING_RATE_CLIP)
        print(f'\n📌 Epoch {epoch+1}/{args.epoch} | LR = {lr:.6f}')

        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        momentum = MOMENTUM_ORIGINAL * (MOMENTUM_DECCAY ** (epoch // MOMENTUM_DECCAY_STEP))
        if momentum < 0.01:
            momentum = 0.01
        classifier.apply(lambda x: bn_momentum_adjust(x, momentum))
        classifier.train()

        for i, (raw_points, points, label, target) in tqdm(enumerate(trainDataLoader), total=len(trainDataLoader)):
            points = points.data.numpy()
            points[:, :, 0:3] = provider.random_scale_point_cloud(points[:, :, 0:3])
            points[:, :, 0:3] = provider.shift_point_cloud(points[:, :, 0:3])
            points = torch.Tensor(points)

            points, label, target = points.float().cuda(), label.long().cuda(), target.long().cuda()
            optimizer.zero_grad()

            with autocast('cuda', enabled=amp):
                # 8,2048,2
                seg_pred = classifier(points)
                seg_pred = seg_pred.contiguous().view(-1, num_part)
                target = target.view(-1, 1)[:, 0]
                loss = criterion(seg_pred, target)
            with custom.helper.Timer('d'):
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            pred_choice = seg_pred.data.max(1)[1]
            correct = pred_choice.eq(target.data).sum().item()
            mean_correct.append(correct / (args.batch_size * args.num_points))

        train_acc = np.mean(mean_correct)
        print(f'✅ Train Acc: {train_acc:.5f} | Loss: {loss:.5f}')

        # ====================== EVAL ======================
        with torch.no_grad():
            all_acc = []
            all_prec = []
            all_sens = []
            all_iou = []
            all_dice = []
            all_hd = []
            all_asd = []

            classifier.eval()

            for batch_id, (raw_points,points, label, target) in tqdm(enumerate(testDataLoader)):
                B, N, _ = points.shape

                xyz_raw = raw_points.detach().numpy()
                points, label, target = points.float().cuda(), label.long().cuda(), target.long().cuda()


                seg_pred = classifier(points)
                seg_pred_np = seg_pred.argmax(dim=-1).cpu().numpy()
                target_np = target.cpu().numpy()

                acc_batch, prec_batch, sens_batch, spec_batch, dice_batch, hd_batch, asd_batch, iou_batch,bnd_prec_batch=metric.evaluate_avg_segmentation_with_batch(
                    xyz_raw, seg_pred_np, target_np,target_class=0,num_cls=num_part)

                all_dice.append(dice_batch)
                all_hd.append(hd_batch)
                all_asd.append(asd_batch)
                all_iou.append(iou_batch)
                all_acc.append(acc_batch)
                all_prec.append(prec_batch)
                all_sens.append(sens_batch)

            mean_acc = np.mean(all_acc)
            mean_precision = np.mean(all_prec)
            mean_sensitivity = np.mean(all_sens)
            mean_iou = np.mean(all_iou)
            mean_dice = np.mean(all_dice)
            mean_asd = np.mean(all_asd)
            mean_hd = np.mean(all_hd)

        # ---------------------- 输出 ----------------------
        print(f'[TEST] Acc: {mean_acc:.4f} | Dice: {mean_dice:.4f} | ASD: {mean_asd:.4f} | HD95: {mean_hd:.4f}')
        print(f'         mIoU: {mean_iou:.4f} ')

        # ---------------------- 保存：按 Dice 最优 ----------------------
        if mean_dice > best_dice:
            best_dice = mean_dice
            best_epoch = epoch + 1
            best_asd = mean_asd
            best_hd95 = mean_hd

            torch.save({
                'epoch': epoch + 1,
                'dice': best_dice,
                'asd': best_asd,
                'hd95': best_hd95,
                'model_state_dict': classifier.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, 'best_model.pth')

            print(f'💡 BEST MODEL SAVED | Epoch {best_epoch} | Dice {best_dice:.4f}')

        # ---------------------- 输出最佳 ----------------------
        print(f'🏆 BEST -> Epoch {best_epoch} | Dice {best_dice:.4f} | ASD {best_asd:.4f} | HD95 {best_hd95:.4f}')

if __name__ == '__main__':
    main()