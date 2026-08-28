#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@Author: Yimin WANG
@Contact: wangyimin80@outlook.com
@File: data.py
@Time: 2026.8
"""


import os
import sys
import glob
import h5py
import numpy as np
import torch
import json
import cv2
import pickle
from torch.utils.data import Dataset

import custom.helper


def load_data_cls(partition):
    download_modelnet40()
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    all_data = []
    all_label = []
    for h5_name in glob.glob(os.path.join(DATA_DIR, 'modelnet40_ply_hdf5_2048', '*%s*.h5'%partition)):
        f = h5py.File(h5_name, 'r+')
        data = f['data'][:].astype('float32')
        label = f['label'][:].astype('int64')
        f.close()
        all_data.append(data)
        all_label.append(label)
    all_data = np.concatenate(all_data, axis=0)
    all_label = np.concatenate(all_label, axis=0)
    return all_data, all_label


import cv2

def load_color_partseg():
    colors = []
    labels = []
    f = open("prepare_data/meta/partseg_colors.txt")
    for line in json.load(f):
        colors.append(line['color'])
        labels.append(line['label'])
    partseg_colors = np.array(colors)
    partseg_colors = partseg_colors[:, [2, 1, 0]]
    partseg_labels = np.array(labels)
    font = cv2.FONT_HERSHEY_SIMPLEX
    img_size = 1350
    img = np.zeros((1350, 1890, 3), dtype="uint8")
    cv2.rectangle(img, (0, 0), (1900, 1900), [255, 255, 255], thickness=-1)
    column_numbers = [4, 2, 2, 4, 4, 3, 3, 2, 4, 2, 6, 2, 3, 3, 3, 3]
    column_gaps = [320, 320, 300, 300, 285, 285]
    color_size = 64
    color_index = 0
    label_index = 0
    row_index = 16
    for row in range(0, img_size):
        column_index = 32
        for column in range(0, img_size):
            color = partseg_colors[color_index]
            label = partseg_labels[label_index]
            length = len(str(label))
            cv2.rectangle(img, (column_index, row_index), (column_index + color_size, row_index + color_size),
                          color=(int(color[0]), int(color[1]), int(color[2])), thickness=-1)
            img = cv2.putText(img, label, (column_index + int(color_size * 1.15), row_index + int(color_size / 2)),
                              font,
                              0.76, (0, 0, 0), 2)
            column_index = column_index + column_gaps[column]
            color_index = color_index + 1
            label_index = label_index + 1
            if color_index >= 50:
                cv2.imwrite("prepare_data/meta/partseg_colors.png", img, [cv2.IMWRITE_PNG_COMPRESSION, 0])
                return np.array(colors)
            elif (column + 1 >= column_numbers[row]):
                break
        row_index = row_index + int(color_size * 1.3)
        if (row_index >= img_size):
            break


def load_color_semseg():
    colors = []
    labels = []
    f = open("prepare_data/meta/semseg_colors.txt")
    for line in json.load(f):
        colors.append(line['color'])
        labels.append(line['label'])
    semseg_colors = np.array(colors)
    semseg_colors = semseg_colors[:, [2, 1, 0]]
    partseg_labels = np.array(labels)
    font = cv2.FONT_HERSHEY_SIMPLEX
    img_size = 1500
    img = np.zeros((500, img_size, 3), dtype="uint8")
    cv2.rectangle(img, (0, 0), (img_size, 750), [255, 255, 255], thickness=-1)
    color_size = 64
    color_index = 0
    label_index = 0
    row_index = 16
    for _ in range(0, img_size):
        column_index = 32
        for _ in range(0, img_size):
            color = semseg_colors[color_index]
            label = partseg_labels[label_index]
            length = len(str(label))
            cv2.rectangle(img, (column_index, row_index), (column_index + color_size, row_index + color_size),
                          color=(int(color[0]), int(color[1]), int(color[2])), thickness=-1)
            img = cv2.putText(img, label, (column_index + int(color_size * 1.15), row_index + int(color_size / 2)),
                              font,
                              0.7, (0, 0, 0), 2)
            column_index = column_index + 200
            color_index = color_index + 1
            label_index = label_index + 1
            if color_index >= 13:
                cv2.imwrite("prepare_data/meta/semseg_colors.png", img, [cv2.IMWRITE_PNG_COMPRESSION, 0])
                return np.array(colors)
            elif (column_index >= 1280):
                break
        row_index = row_index + int(color_size * 1.3)
        if (row_index >= img_size):
            break  
    

def translate_pointcloud(pointcloud):
    xyz1 = np.random.uniform(low=2./3., high=3./2., size=[3])
    xyz2 = np.random.uniform(low=-0.2, high=0.2, size=[3])
       
    translated_pointcloud = np.add(np.multiply(pointcloud, xyz1), xyz2).astype('float32')
    return translated_pointcloud


def jitter_pointcloud(pointcloud, sigma=0.01, clip=0.02):
    N, C = pointcloud.shape
    pointcloud += np.clip(sigma * np.random.randn(N, C), -1*clip, clip)
    return pointcloud


def rotate_pointcloud(pointcloud):
    theta = np.pi*2 * np.random.uniform()
    rotation_matrix = np.array([[np.cos(theta), -np.sin(theta)],[np.sin(theta), np.cos(theta)]])
    pointcloud[:,[0,2]] = pointcloud[:,[0,2]].dot(rotation_matrix) # random rotation (x,z)
    return pointcloud


class ModelNet40(Dataset):
    def __init__(self, num_points, partition='train'):
        self.data, self.label = load_data_cls(partition)
        self.num_points = num_points
        self.partition = partition        

    def __getitem__(self, item):
        pointcloud = self.data[item][:self.num_points]
        label = self.label[item]
        if self.partition == 'train':
            pointcloud = translate_pointcloud(pointcloud)
            np.random.shuffle(pointcloud)
        return pointcloud, label

    def __len__(self):
        return self.data.shape[0]


class OralPartPredict(Dataset):
    def __init__(
            self,
            data_root,  # folder path where txt files are stored
            num_points=2048,  # number of sampled points
            visual_color=False,  # whether to load segmentation color map (for visualization)
            load_gt_seg=False,  # prediction set has no ground truth by default, disabled
            class_choice = None

    ):
        self.data_root = data_root
        self.num_points = num_points
        self.visual_color = visual_color
        self.load_gt_seg = load_gt_seg

        # ========== Oral binary segmentation configuration: teeth 0 / hard palate 1 ==========
        self.seg_num_all = 2
        self.part_names = {0: "teeth", 1: "hard palate"}

        # Traverse the folder and collect all txt files
        self.file_list = []
        for fname in sorted(os.listdir(self.data_root)):
            if fname.lower().endswith(".txt"):
                self.file_list.append(fname)

        # Color map (keep interface compatible with existing visualization code)
        self.partseg_colors = self._get_color_map() if self.visual_color else None

    def _get_color_map(self):
        """Simple color map, replacing load_color_partseg"""
        return {
            0: [1.0, 0.3, 0.3],  # teeth red
            1: [0.3, 0.8, 1.0]  # hard palate light blue
        }

    def __getitem__(self, item):
        fname = self.file_list[item]
        file_path = os.path.join(self.data_root, fname)

        # Read txt, only take the first three XYZ columns
        pts = np.loadtxt(file_path).astype(np.float32)
        raw_points = pts[:, :3]

        # If the number of points is insufficient/excessive, resample uniformly to num_points
        n_pts = raw_points.shape[0]
        if n_pts >= self.num_points:
            sample_idx = np.random.choice(n_pts, self.num_points, replace=False)
        else:
            sample_idx = np.random.choice(n_pts, self.num_points, replace=True)
        raw_points = raw_points[sample_idx]
        # Normalize
        point_xyz = pc_normalize(raw_points)

        return raw_points,point_xyz,fname

    def __len__(self):
        return len(self.file_list)


def pc_normalize(pc):
    centroid = np.mean(pc, axis=0)
    pc = pc - centroid
    m = np.max(np.sqrt(np.sum(pc ** 2, axis=1)))
    pc = pc / m
    return pc


# Keep your existing utility functions translate_pointcloud / rotate_pointcloud / jitter_pointcloud / pc_normalize

class ShapeNetPart(Dataset):
    """
    Hard palate point cloud segmentation dataset, uniformly supports train/val/test/predict modes.
    Field definitions:
    seg: per-point segmentation label (foreground hard palate 0 / background 1), not available in predict mode
    cls: int global sample category label (only single category in this project)
    """
    def __init__(self, root = './data/shapenet', npoints=2048, split='test', class_choice=None,
                 normal_channel=False, augment=False):
        self.npoints = npoints
        self.root = root
        self.catfile = os.path.join(self.root, 'synsetoffset2category.txt')
        self.cat = {}
        self.normal_channel = normal_channel
        self.seg_num_all = 2
        self.augment= augment
        self.split = split

        with open(self.catfile, 'r') as f:
            for line in f:
                ls = line.strip().split()
                self.cat[ls[0]] = ls[1]
        self.cat = {k: v for k, v in self.cat.items()}
        self.classes_original = dict(zip(self.cat, range(len(self.cat))))  # categories

        if not class_choice is  None:
            self.cat = {k:v for k,v in self.cat.items() if k in class_choice}
        # print(self.cat)

        self.meta = {}
        # Load training, validation and test sets
        with open(os.path.join(self.root, 'train_test_split', 'shuffled_train_file_list.json'), 'r') as f:
            train_ids = set([str(d.split('/')[2]) for d in json.load(f)])
        with open(os.path.join(self.root, 'train_test_split', 'shuffled_val_file_list.json'), 'r') as f:
            val_ids = set([str(d.split('/')[2]) for d in json.load(f)])
        with open(os.path.join(self.root, 'train_test_split', 'shuffled_test_file_list.json'), 'r') as f:
            test_ids = set([str(d.split('/')[2]) for d in json.load(f)])
        with open(os.path.join(self.root, 'train_test_split', 'shuffled_pred_file_list.json'), 'r') as f:
            pred_ids = set([str(d.split('/')[2]) for d in json.load(f)])
        for item in self.cat:
            # print('category', item)
            self.meta[item] = []
            dir_point = os.path.join(self.root, self.cat[item]) # get each folder path
            fns = sorted(os.listdir(dir_point)) # get all files in the folder
            # print(fns[0][0:-4])
            # Find data corresponding to training, validation and test sets
            if split == 'trainval':
                fns = [fn for fn in fns if ((fn[0:-4] in train_ids) or (fn[0:-4] in val_ids))]
            elif split == 'train':
                fns = [fn for fn in fns if fn[0:-4] in train_ids]
            elif split == 'val':
                fns = [fn for fn in fns if fn[0:-4] in val_ids]
            elif split == 'test':
                fns = [fn for fn in fns if fn[0:-4] in test_ids]
            elif split == 'predict':
                fns = [fn for fn in fns if fn[0:-4] in pred_ids]
            else:
                print('Unknown split: %s. Exiting..' % (split))
                exit(-1)

            # print(os.path.basename(fns))
            for fn in fns:
                token = (os.path.splitext(os.path.basename(fn))[0])
                # store file path for each category
                self.meta[item].append(os.path.join(dir_point, token + '.txt'))

        self.datapath = []
        for item in self.cat:
            for fn in self.meta[item]:
                self.datapath.append((item, fn))

        self.classes = {}
        for i in self.cat.keys():
            self.classes[i] = self.classes_original[i]

        # Mapping from category ('Maxillary') to a list of int [0, 1] as segmentation labels
        self.seg_classes = {'Maxillary': [0, 1]}

        # for cat in sorted(self.seg_classes.keys()):
        #     print(cat, self.seg_classes[cat])

        self.cache = {}  # cache key:index, value tuple distinguishing whether seg exists
        self.cache_size = 20000

    def __getitem__(self, index):
        fn_info = self.datapath[index]
        cat_name = fn_info[0]  # category string name, returned in predict mode
        cls_idx = self.classes[cat_name]  # cls: global sample category index
        cls = np.array([cls_idx]).astype(np.int32)

        # Uniform point cloud reading, predict does not read seg, cache only stores (point_set, cls); other modes read seg, cache stores (point_set, cls, seg)
        if self.split == "predict":
            if index in self.cache:
                point_set, cls = self.cache[index]
                seg = None
            else:
                data = np.loadtxt(fn_info[1]).astype(np.float32)
                if not self.normal_channel:
                    point_set = data[:, 0:3]
                else:
                    point_set = data[:, 0:6]
                seg = None
                if len(self.cache) < self.cache_size:
                    self.cache[index] = (point_set, cls)

            # predict pipeline: normalization + sampling, no augmentation, no raw point cloud, no seg
            point_set[:, 0:3] = pc_normalize(point_set[:, 0:3])
            choice = np.random.choice(len(point_set), self.npoints, replace=True)
            point_set = point_set[choice, :]
            return point_set, cls, cat_name

        # train / val / test branch: with seg labels
        if index in self.cache:
            point_set, cls, seg = self.cache[index]
        else:
            data = np.loadtxt(fn_info[1]).astype(np.float32)
            if not self.normal_channel:
                point_set = data[:, 0:3]
            else:
                point_set = data[:, 0:6]
            seg = data[:, -1].astype(np.int32)  # seg: per-point segmentation label, 0 hard palate / 1 background
            if len(self.cache) < self.cache_size:
                self.cache[index] = (point_set, cls, seg)

        # Uniform sampling
        choice = np.random.choice(len(seg), self.npoints, replace=True)
        point_set = point_set[choice, :]
        seg = seg[choice]

        # Backup of original un-augmented point cloud
        point_raw = point_set.copy()

        # Only enable data augmentation for training set
        if self.split == "train" and self.augment:
            point_set[:, :3] = translate_pointcloud(point_set[:, :3])
            point_set[:, :3] = rotate_pointcloud(point_set[:, :3])
            point_set[:, :3] = jitter_pointcloud(point_set[:, :3], sigma=0.008, clip=0.016)

        # Normalization
        point_set[:, 0:3] = pc_normalize(point_set[:, 0:3])

        return point_raw, point_set, seg, cls

    def __len__(self):
        return len(self.datapath)


if __name__ == '__main__':
    train = ModelNet40(1024)
    test = ModelNet40(1024, 'test')
    data, label = train[0]
    print(data.shape)
    print(label.shape)

    trainval = ShapeNetPart(4096, 'trainval')
    test = ShapeNetPart(4096, 'test')
    data, label, seg = trainval[0]
    print(data.shape)
    print(label.shape)
    print(seg.shape)

    train = S3DIS(4096)
    test = S3DIS(4096, 'test')
    data, seg = train[0]
    print(data.shape)
    print(seg.shape)

    train = ScanNet(4096)
    test = ScanNet(4096, 'test')
    data, seg = train[0]
    print(data.shape)
    print(seg.shape)