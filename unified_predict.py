import os
# Must be placed before import torch !!
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


import yaml
import torch
from torch.utils.data import DataLoader
from data import OralPartPredict
from PointCNN.model import PointCNN

import argparse
from custom import seed_util,helper
import platform
from tqdm import tqdm
import sys
import numpy as np
import random

def worker_init_fn(worker_id):
    # Keep consistent with your fixed seed 42
    seed = 42
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)

def to_categorical(y, num_classes):
    """Convert class labels to one-hot"""
    new_y = torch.eye(num_classes)[y.cpu().numpy(), ]
    return new_y.to(y.device)

def save_pointcloud_to_txt(points_with_seg, save_path):
    """
    points_with_seg: tensor [N,4]  x,y,z,seg
    """
    # tensor -> cpu numpy
    arr = points_with_seg.detach().cpu().numpy()
    # fmt: %.6f for coordinates, segmentation label saved as integer
    np.savetxt(save_path, arr, fmt="%.8f %.8f %.8f %d")

def predict(args, io):
    with open(os.path.join(".", "config.txt"), "r", encoding="utf-8") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    root = config["predict_data_root"]
    save_root = config["predict_save_root"]
    # Build prediction dataset
    predict_set = OralPartPredict(
        data_root=root,
        num_points=2048,
        visual_color=False,
        load_gt_seg=False,
        class_choice=args.class_choice
    )

    # Windows worker compatibility logic, consistent with train/val
    worker_num = 4 if platform.system() != "Windows" else 0
    test_loader = DataLoader(predict_set, batch_size=1, shuffle=False,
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


    pbar_test = tqdm(test_loader, desc="[Test]", ncols=110, file=sys.stderr)
    with torch.no_grad():
        for raw_points, points, fname in pbar_test:
            bs = points.shape[0]
            # GPU transfer, unified variable names raw_points/points/seg/cls as in val
            points = points.cuda()
            raw_points =raw_points.cuda()
            # one-hot generation uses the training wrapper, remove manual numpy-style writing, unify logic
            cls=torch.tensor([0])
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
            raw_points=raw_points.squeeze()
            pred=pred.squeeze().unsqueeze(-1)
            write_in=torch.concat([raw_points,pred],dim=-1)
            print(write_in.shape)
            save_file = os.path.join(save_root, fname[0])
            save_pointcloud_to_txt(write_in, save_file)



# ===================== Command line arguments =====================
def get_args():
    parser = argparse.ArgumentParser("Four backbone pointcloud segmentation")
    parser.add_argument("--exp_name", type=str, default="exp_pcnn_compreglo")
    parser.add_argument("--model", type=str, default="pcnn", choices=["dgcnn", "pcnn", "pointnet2", "pct"])
    parser.add_argument("--class_choice", type=str, default="Maxillary")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_class", type=int, default=1)
    parser.add_argument("--num_part", type=int, default=2)
    parser.add_argument("--num_points", type=int, default=2048)
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--emb_dims", type=int, default=1024)
    parser.add_argument("--model_path", type=str, default="outputs/exp_pcnn/models/best_model.pth")
    parser.add_argument("--augment", type=bool, default=False)
    parser.add_argument("--input_dim", type=int, default=3)
    args = parser.parse_args()
    args.cuda = not args.no_cuda and torch.cuda.is_available()
    return args


if __name__ == "__main__":
    args = get_args()
    # Fix random seed
    seed_util.setup_seed(args.seed, args.cuda)
    io = helper.IOStream(os.path.join("outputs", args.exp_name, "run.log"))
    io.cprint(f"Cmd args:{args}")
    predict(args,io)