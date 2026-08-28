# *_*coding:utf-8 *_*
import os
import json
import warnings
import numpy as np
from torch.utils.data import Dataset
warnings.filterwarnings('ignore')

def pc_normalize(pc):
    centroid = np.mean(pc, axis=0)
    pc = pc - centroid
    m = np.max(np.sqrt(np.sum(pc ** 2, axis=1)))
    pc = pc / m
    return pc

class PartNormalDataset(Dataset):
    def __init__(self,root = 'D:/PointSeg/data/shapenet', npoints=4096, split='train', class_choice=None, normal_channel=False):
        self.npoints = npoints
        self.root = root
        self.catfile = os.path.join(self.root, 'synsetoffset2category.txt')
        self.cat = {}
        self.normal_channel = normal_channel


        with open(self.catfile, 'r') as f:
            for line in f:
                ls = line.strip().split()
                self.cat[ls[0]] = ls[1]
        self.cat = {k: v for k, v in self.cat.items()}
        self.classes_original = dict(zip(self.cat, range(len(self.cat))))  # 类别

        if not class_choice is  None:
            self.cat = {k:v for k,v in self.cat.items() if k in class_choice}
        # print(self.cat)

        self.meta = {}
        # 加载训练集、验证集和测试集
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
            dir_point = os.path.join(self.root, self.cat[item]) # 获取每个文件夹路径
            fns = sorted(os.listdir(dir_point)) # 获取文件夹所有文件
            # print(fns[0][0:-4])
            # 将训练集、验证集和测试集对应的数据找到
            if split == 'trainval':
                fns = [fn for fn in fns if ((fn[0:-4] in train_ids) or (fn[0:-4] in val_ids))]
            elif split == 'train':
                fns = [fn for fn in fns if fn[0:-4] in train_ids]
            elif split == 'val':
                fns = [fn for fn in fns if fn[0:-4] in val_ids]
            elif split == 'test':
                fns = [fn for fn in fns if fn[0:-4] in test_ids]
            elif split == 'pred':
                fns = [fn for fn in fns if fn[0:-4] in pred_ids]
            else:
                print('Unknown split: %s. Exiting..' % (split))
                exit(-1)

            # print(os.path.basename(fns))
            for fn in fns:
                token = (os.path.splitext(os.path.basename(fn))[0])
                # 存放每个类别对应的文件路径
                self.meta[item].append(os.path.join(dir_point, token + '.txt'))

        self.datapath = []
        for item in self.cat:
            for fn in self.meta[item]:
                self.datapath.append((item, fn))

        self.classes = {}
        for i in self.cat.keys():
            self.classes[i] = self.classes_original[i]

        # Mapping from category ('Chair') to a list of int [10,11,12,13] as segmentation labels
        self.seg_classes = {'Maxillary_central_incisor': [0, 1]}

        # for cat in sorted(self.seg_classes.keys()):
        #     print(cat, self.seg_classes[cat])

        self.cache = {}  # from index to (point_set, cls, seg) tuple
        self.cache_size = 20000
    
    # # 训练和测试打开这个文件
    def __getitem__(self, index):
        if index in self.cache:
            point_set, cls, seg = self.cache[index]
        else:
            fn = self.datapath[index]    # 取到对应的类别和路径
            cat = self.datapath[index][0]  # 取到对应的类别
            cls = self.classes[cat]    # 取到对应的类别索引
            cls = np.array([cls]).astype(np.int32)
            data = np.loadtxt(fn[1]).astype(np.float32)   # 取到对应的点坐标和类别
            if not self.normal_channel:
                point_set = data[:, 0:3]    # 取到点的坐标
            else:
                point_set = data[:, 0:6]
            seg = data[:, -1].astype(np.int32)   # 取到点的类别
            if len(self.cache) < self.cache_size:
                self.cache[index] = (point_set, cls, seg)   # 点的坐标、类别和每个点的类别
        
        point_set[:, 0:3] = pc_normalize(point_set[:, 0:3])    # 归一化
        
        choice = np.random.choice(len(seg), self.npoints, replace=True)   # 随机选择2048个点
        # resample
        point_set = point_set[choice, :]   # 获取随机选择点的坐标
        seg = seg[choice]    # 获取随机选择点的类别
    #
        return point_set, cls, seg
    '''
    # 预测打开这个文件
    def __getitem__(self, index):
        if index in self.cache:
            # point_set, cls, seg = self.cache[index]
            point_set, cls = self.cache[index]
        else:
            fn = self.datapath[index]    # 取到对应的类别和路径
            cat = self.datapath[index][0]  # 取到对应的类别
            cls = self.classes[cat]    # 取到对应的类别索引
            cls = np.array([cls]).astype(np.int32)
            data = np.loadtxt(fn[1]).astype(np.float32)   # 取到对应的点坐标和类别
            if not self.normal_channel:
                point_set = data[:, 0:3]    # 取到点的坐标
            else:
                point_set = data[:, 0:6]
            # seg = data[:, -1].astype(np.int32)   # 取到点的类别
            if len(self.cache) < self.cache_size:
                # self.cache[index] = (point_set, cls, seg)   # 点的坐标、类别和每个点的类别
                self.cache[index] = (point_set, cls)  # 点的坐标、类别和每个点的类别
        point_set[:, 0:3] = pc_normalize(point_set[:, 0:3])    # 归一化

        choice = np.random.choice(len(point_set), self.npoints, replace=True)   # 随机选择2048个点
        # resample
        point_set = point_set[choice, :]   # 获取随机选择点的坐标
        # seg = seg[choice]    # 获取随机选择点的类别

        return point_set, cls
        '''

    def __len__(self):
        return len(self.datapath)



