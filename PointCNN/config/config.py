import torch
import time
import math
from typing import Dict, Any

#只跑口腔可以直接废除

# ===================== 全局常量（统一管理，方便修改） =====================
PROJECT_NAME = "PointCNN"
DEFAULT_OPTIMIZER = "ADAM"
EMPTY_DESC = ""
DEFAULT_SORTING_METHOD = None
DEFAULT_ROT_SCALING_ZERO = [0, 0, 0, 'u']
DEFAULT_JITTER_VAL = 0.0

# 固定可用清单（仅枚举，不写业务逻辑）
DATASET_AVAILABLE = ["ModelNet40", "ModelNet10", "Mnist", "ScanNetSeg", "ShapeNetParts", "Cifar10", "S3DIS"]
BASE_MODEL_AVAILABLE = [
    'modelnet_x3_l4', 'modelnet_10_x3_l4', "mnist_x3_l4",
    'scannet_x8_2048_fps', 'shapenet_x8_2048_fps', 'cifar10_x3_l4', 's3dis_x8_2048_fps'
]

# ===================== 工具复用函数（消除重复代码） =====================
def get_dataset_root(dataset_path_dict: Dict, split: str):
    """统一获取train/test路径，消除train/val/test类重复if判断"""
    root = dataset_path_dict[split]
    return root if isinstance(root, str) else root[split]


def get_model_basic_setting(
    sample_num: int,
    data_dim: int,
    use_extra_features: bool = False,
    with_normal: bool = False,
    rotation_range=None,
    scaling_range=None,
    jitter: float = 0.0
) -> Dict[str, Any]:
    """生成基础dataset_setting模板，公共参数统一填充默认值，大幅减少重复字典代码"""
    if rotation_range is None:
        rotation_range = [0, math.pi, 0, 'u']
    if scaling_range is None:
        scaling_range = [0.1, 0.1, 0.1, 'g']
    return {
        "sample_num": sample_num,
        "data_dim": data_dim,
        "use_extra_features": use_extra_features,
        "with_X_transformation": True,
        "with_normal_feature": with_normal,
        "sorting_method": DEFAULT_SORTING_METHOD,
        "rotation_range": rotation_range,
        "rotation_order": 'rxyz',
        "scaling_range": scaling_range,
        "jitter": jitter,
        "jitter_val": DEFAULT_JITTER_VAL,
        "rotation_range_val": DEFAULT_ROT_SCALING_ZERO,
        "scaling_range_val": DEFAULT_ROT_SCALING_ZERO
    }


def gen_time_stamp():
    """统一生成时间戳，多处调用不用重复写strftime"""
    full = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
    short = time.strftime('%y%m%d_%H%M%S')
    return full, short


# ===================== 映射关系（精简，消除重复路径） =====================
# 1. 数据集路径：通用数据集共用同一条路径，仅特殊数据集单独定义
COMMON_TRAIN_TEST_PATH = {
    "train": "/home/jxq/repository/ModelNet40/train_files.txt",
    "test": "/home/jxq/repository/ModelNet40/test_files.txt"
}
DATASET_TO_PATH = {
    "ModelNet40": COMMON_TRAIN_TEST_PATH,
    "ModelNet10": COMMON_TRAIN_TEST_PATH,
    "Mnist": COMMON_TRAIN_TEST_PATH,
    "Cifar10": COMMON_TRAIN_TEST_PATH,
    "S3DIS": COMMON_TRAIN_TEST_PATH,
    "ScanNetSeg": {"train": 2, "test": 2},
    "ShapeNetParts": {"train": "", "test": ""}
}

# 2. 模型 -> 数据集 / 任务 映射（极简字典）
BASE_MODEL_TO_DATASET = {
    "modelnet_x3_l4": "ModelNet40",
    "modelnet_10_x3_l4": "ModelNet10",
    "mnist_x3_l4": "Mnist",
    "shapenet_x8_2048_fps": "ShapeNetParts",
    "cifar10_x3_l4": "Cifar10",
    "s3dis_x8_2048_fps": "S3DIS"
}
BASE_MODEL_TO_TASK = {
    "modelnet_x3_l4": "cls",
    "modelnet_10_x3_l4": "cls",
    "mnist_x3_l4": "cls",
    "cifar10_x3_l4": "cls",
    "shapenet_x8_2048_fps": "seg",
    "s3dis_x8_2048_fps": "seg"
}

# 3. 各模型数据集增强配置（复用模板函数，行数减少60%）
BASE_MODEL_TO_DATASET_SETTING = {
    "modelnet_x3_l4": get_model_basic_setting(
        sample_num=2048, data_dim=3, use_extra_features=False, with_normal=True
    ),
    "modelnet_10_x3_l4": get_model_basic_setting(
        sample_num=1024, data_dim=3, use_extra_features=False, with_normal=False
    ),
    "mnist_x3_l4": get_model_basic_setting(
        sample_num=2048, data_dim=6, use_extra_features=True, with_normal=True
    ),
    "cifar10_x3_l4": get_model_basic_setting(
        sample_num=512, data_dim=6, use_extra_features=True, with_normal=False,
        rotation_range=[0, 0, [0, math.pi], 'g'],
        scaling_range=[0.0, [0.01], 0.0, 'u']
    ),
    "scannet_x8_2048_fps": get_model_basic_setting(
        sample_num=2048, data_dim=3, use_extra_features=False, with_normal=False,
        rotation_range=[math.pi / 72, math.pi, math.pi / 72, 'u'],
        scaling_range=[0.05, 0.05, 0.05, 'g']
    ),
    "shapenet_x8_2048_fps": get_model_basic_setting(
        sample_num=2048, data_dim=3, use_extra_features=False, with_normal=False,
        rotation_range=[0, 0, 0, 'u'],
        scaling_range=[0.0, 0.0, 0.0, 'g'],
        jitter=0.001
    ),
    "s3dis_x8_2048_fps": get_model_basic_setting(
        sample_num=2048, data_dim=9, use_extra_features=True, with_normal=True,
        rotation_range=[0, 0, 0, 'u'],
        scaling_range=[0.0, 0.0, 0.0, 'g'],
        jitter=0.001
    )
}

# 4. 训练超参模板（统一结构，不再重复写一整段if/elif）
BASE_MODEL_TRAIN_CFG = {
    "modelnet_x3_l4": {
        "bs_train": 128, "bs_val": 128, "bs_test": 128, "epoch": 10,
        "eps": 1e-2, "lr_base": 0.01, "decay_step": 8000, "decay_rate": 0.5,
        "lr_min": 1e-6, "wd": 1e-5, "val_step": 5
    },
    "modelnet_10_x3_l4": {
        "bs_train": 32, "bs_val": 32, "bs_test": 32, "epoch": 200,
        "eps": 1e-2, "lr_base": 0.01, "decay_step": 8000, "decay_rate": 0.5,
        "lr_min": 1e-6, "wd": 1e-5, "val_step": 5
    },
    "mnist_x3_l4": {
        "bs_train": 128, "bs_val": 128, "bs_test": 128, "epoch": 10,
        "eps": 1e-2, "lr_base": 0.01, "decay_step": 8000, "decay_rate": 0.5,
        "lr_min": 1e-6, "wd": 1e-5, "val_step": 5
    },
    "cifar10_x3_l4": {
        "bs_train": 200, "bs_val": 200, "bs_test": 200, "epoch": 1024,
        "eps": 1e-2, "lr_base": 0.01, "decay_step": 8000, "decay_rate": 0.5,
        "lr_min": 1e-6, "wd": 1e-5, "val_step": 500
    },
    "shapenet_x8_2048_fps": {
        "bs_train": 16, "bs_val": 8, "bs_test": 1, "epoch": 150,
        "eps": 1e-3, "lr_base": 4e-4, "decay_step": 30, "decay_rate": 0.8,
        "lr_min": 1e-5, "wd": 0.0, "val_step": 1
    },
    "s3dis_x8_2048_fps": {
        "bs_train": 16, "bs_val": 16, "bs_test": 16, "epoch": 1024,
        "eps": 1e-3, "lr_base": 0.005, "decay_step": 5000, "decay_rate": 0.8,
        "lr_min": 1e-6, "wd": 1e-8, "val_step": 500
    }
}

# ===================== 运行时全局配置生成类（支持外部注入base_model覆盖默认） =====================
class PointCNNConfig:
    def __init__(self, base_model: str = "shapenet_x8_2048_fps", external_args=None):
        """
        :param base_model: 基础模型标识，默认shapenet，可从命令行args传入
        :param external_args: 外部args字典，可覆盖内部超参（兼容你的get_args）
        """
        self.base_model = base_model
        self.external_args = external_args if external_args is not None else dict()
        self._init_basic_mapping()
        self._init_device()
        self._init_time_stamp()
        self._init_static_flag()
        self._init_train_val_test_cfg()
        self._init_log_ckpt_path()

    def _init_basic_mapping(self):
        # 映射数据集、任务、路径、增强配置
        self.dataset = BASE_MODEL_TO_DATASET[self.base_model]
        self.task = BASE_MODEL_TO_TASK[self.base_model]
        self.dataset_dir = DATASET_TO_PATH[self.dataset]
        self.dataset_setting = BASE_MODEL_TO_DATASET_SETTING[self.base_model]
        self.train_cfg = BASE_MODEL_TRAIN_CFG[self.base_model]

    def _init_device(self):
        # 设备逻辑，精简去除未使用available_gpus变量
        self.use_gpu = torch.cuda.is_available()
        self.device = torch.device("cuda") if self.use_gpu else torch.device("cpu")
        self.num_workers = 0
        self.print_freq = 10

    def _init_time_stamp(self):
        self.full_ts, self.short_ts = gen_time_stamp()

    def _init_static_flag(self):
        # 静态开关，支持外部args覆盖
        self.dropout = self.external_args.get("dropout", True)
        self.dropmax = False
        self.without_bn = True
        self.first_kernel = 7
        self.pretrained_model = self.external_args.get("model_path", "")
        self.process = self.external_args.get("process", "TRAIN")
        self.daemon_mode = False
        self.backup_code = False

    def _init_train_val_test_cfg(self):
        # 统一封装train/validation/test路径读取，消除重复代码
        class TrainCfg:
            root_dir = get_dataset_root(self.dataset_dir, "train")
            resume = False
            resume_epoch = None
            batch_size = self.external_args.get("train_batch_size", self.train_cfg["bs_train"])
            num_epochs = self.external_args.get("epochs", self.train_cfg["epoch"])
            optimizer = DEFAULT_OPTIMIZER
            epsilon = self.train_cfg["eps"]
            learning_rate_base = self.external_args.get("lr", self.train_cfg["lr_base"])
            decay_steps = self.external_args.get("step_size", self.train_cfg["decay_step"])
            decay_rate = self.train_cfg["decay_rate"]
            learning_rate_min = self.train_cfg["lr_min"]
            weight_decay = self.external_args.get("weight_decay", self.train_cfg["wd"])

        class ValCfg:
            root_dir = get_dataset_root(self.dataset_dir, "test")
            pretrained_model = ""
            batch_size = self.external_args.get("val_batch_size", self.train_cfg["bs_val"])
            step_val = self.train_cfg["val_step"]

        class TestCfg:
            root_dir = get_dataset_root(self.dataset_dir, "test")
            pretrained_model = ""
            batch_size = self.external_args.get("test_batch_size", self.train_cfg["bs_test"])

        self.train = TrainCfg()
        self.validation = ValCfg()
        self.test = TestCfg()

    def _init_log_ckpt_path(self):
        # 日志、ckpt路径生成逻辑
        if self.base_model not in BASE_MODEL_AVAILABLE:
            self.instance_name = f"{self.base_model}{EMPTY_DESC}_{self.first_kernel}"
            self.instance_name += "_dropout" if self.dropout else ""
        else:
            self.instance_name = f"{self.base_model}{EMPTY_DESC}"

        self.comment = f"{self.instance_name}_{self.short_ts}"
        if self.process != "TEST":
            self.comment = self.pretrained_model
            self.daemon_mode = False
            self.backup_code = False

        self.result_root = f"rst-{PROJECT_NAME}"
        self.result_sub_folder = f"{self.result_root}/{self.comment}"
        self.ckpt_file = f"{self.result_sub_folder}/ckpt.pth"
        self.resume_ckpt_file = "rst-PointCNN/shapenet_x8_2048_fps_260116_202347/ckpt.pth"

        # 同步更新val/test预训练路径
        self.validation.pretrained_model = self.ckpt_file
        self.test.pretrained_model = self.ckpt_file


# ===================== 兼容原有脚本：默认实例（不改动旧调用逻辑） =====================
# 原代码直接使用的全局cfg实例，默认shapenet分割
cfg = PointCNNConfig(base_model="shapenet_x8_2048_fps")
# 如需外部args注入示例：
# from argparse import Namespace
# args = Namespace(model="pcnn", train_batch_size=8, lr=4e-4, epochs=150)
# cfg = PointCNNConfig(base_model="shapenet_x8_2048_fps", external_args=vars(args))