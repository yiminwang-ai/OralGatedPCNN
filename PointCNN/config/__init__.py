import platform                     # 新增：平台判断
import os
import shutil
import time
import os.path as osp
import torch.backends.cudnn as cudnn
from .config import *
# --------------  Windows 兼容版 init_env  --------------
def init_env():
    # 拉入配置变量（假设 from .config import * 已执行）
    os.environ['CUDA_VISIBLE_DEVICES'] = available_gpus
    cudnn.benchmark = True

    def check_dir(path, create=True):
        if not osp.exists(path):
            if create:
                os.makedirs(path, exist_ok=True)   # 兼容深层目录
            else:
                raise FileNotFoundError(f"{path} not exist")

    check_dir(result_root,   create=True)
    check_dir(result_sub_folder, create=True)

    if backup_code:
        print("Working Directory: " + os.path.abspath('.'))
        backup = osp.join(result_sub_folder, osp.basename(osp.abspath(".")))
        print('Backup code to {}'.format(backup))
        # 忽略 .git 和编译缓存，避免 Windows 占用报错
        shutil.copytree(
            ".", backup,
            ignore=shutil.ignore_patterns('*.pyc', '__pycache__', '.git', '*.log')
        )

    if daemon_mode:
        if platform.system() == 'Windows':
            # Windows 无 daemon，用普通文件日志即可
            log_file = osp.abspath(osp.join(result_sub_folder, 'rst.log'))
            print(f'Daemon mode skipped on Windows. '
                  f'Stdout/err will go to {log_file}')
            # 你可以手动把后续 print 重定向，或用 pythonw 运行
        else:
            # --------- 原 Unix daemon 逻辑 ----------
            import daemon
            log_file = osp.abspath(osp.join(result_sub_folder, 'rst.log'))
            print("Daemon mode! stdout and stderr will be redirected to {}".format(log_file))
            outfile = open(log_file, 'w')
            ctx = daemon.DaemonContext(
                working_directory=os.getcwd(),
                umask=0o002,
                stdout=outfile,
                stderr=outfile
            )
            ctx.open()
            print("[{}] Daemon mode, pid: {}, GPUs: {}".format(
                time.asctime(), os.getpid(), available_gpus))