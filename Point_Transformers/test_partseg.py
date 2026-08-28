"""
Author: Benny
Test Fixed & Cleaned
"""
import os
import torch
import shutil
import provider
import numpy as np
import yaml
import importlib
from tqdm import tqdm
from dataset import PartNormalDataset
import hydra
import omegaconf
import custom.metric as metric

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

@hydra.main(version_base=None, config_path='config', config_name='partseg')
def main(args):
    omegaconf.OmegaConf.set_struct(args, False)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    with open('../config.txt') as f:
        root_cfg = yaml.load(f.read(), Loader=yaml.FullLoader)
        root = root_cfg['data_root']

    TEST_DATASET = PartNormalDataset(root=root, npoints=args.num_point, split='test', normal_channel=args.normal)
    testDataLoader = torch.utils.data.DataLoader(TEST_DATASET, batch_size=args.batch_size, shuffle=False, num_workers=0)

    args.input_dim = 4
    args.num_class = 2
    num_category = 1
    num_part = args.num_class

    # 模型构建
    model_module = importlib.import_module(f'models.{args.model.name}.model')
    classifier = getattr(model_module, "PointTransformerSeg")(args).cuda()

    try:
        checkpoint = torch.load('./trained/best_model_base63.pth', weights_only=False)
        classifier.load_state_dict(checkpoint['model_state_dict'])
        print('✅ Loaded best model successfully')
    except Exception as e:
        print(e)
        print('❌ Model load failed')
        return

    with torch.no_grad():
        all_acc = []
        all_prec = []
        all_sens = []
        all_iou = []
        all_dice = []
        all_hd = []
        all_asd = []

        classifier.eval()

        for batch_id, (raw_points, points, label, target) in tqdm(enumerate(testDataLoader)):
            B, N, _ = points.shape
            xyz_raw = raw_points.detach().numpy()
            points, label, target = points.float().cuda(), label.long().cuda(), target.long().cuda()

            seg_pred = classifier(torch.cat([points, to_categorical(label, num_category).repeat(1, points.shape[1], 1)], -1))
            seg_pred_np = seg_pred.argmax(dim=-1).cpu().numpy()
            target_np = target.cpu().numpy()

            # ---------------------- 批量指标计算 ----------------------
            acc_batch, prec_batch, sens_batch, dice_batch, hd_batch, asd_batch, iou_batch = metric.evaluate_avg_segmentation_with_batch(
                xyz_raw, seg_pred_np, target_np, target_class=0, num_cls=num_part)

            all_dice.append(dice_batch)
            all_hd.append(hd_batch)
            all_asd.append(asd_batch)
            all_iou.append(iou_batch)
            all_acc.append(acc_batch)
            all_prec.append(prec_batch)
            all_sens.append(sens_batch)



        # ---------------------- 最终平均 ----------------------
        mean_acc = np.mean(all_acc)
        mean_precision = np.mean(all_prec)
        mean_sensitivity = np.mean(all_sens)
        mean_iou = np.mean(all_iou)
        mean_dice = np.mean(all_dice)
        mean_asd = np.mean(all_asd)
        mean_hd = np.mean(all_hd)

        # ---------------------- 输出 ----------------------
        print('\n' + '='*60)
        print(f'[✅ TEST RESULT]')
        print(f'Acc       = {mean_acc:.4f}')
        print(f'Sens      = {mean_sensitivity:.4f}')
        print(f'Prec      = {mean_precision:.4f}')
        print(f'Dice      = {mean_dice:.4f}')
        print(f'IoU       = {mean_iou:.4f}')
        print(f'HD95      = {mean_hd:.4f} mm')
        print(f'ASD       = {mean_asd:.4f} mm')
        print('='*60)

if __name__ == '__main__':
    main()