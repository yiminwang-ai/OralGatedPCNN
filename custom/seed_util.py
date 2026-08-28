def setup_seed(seed: int, use_cuda: bool = True, deterministic: bool = True):
    """One‑click set all random seeds (CUDA-aware)"""
    import random
    import numpy as np
    import torch
    import os

    print(f"🔒 Locking seeds (seed={seed}, cuda={use_cuda})")

    # 1. Python & NumPy
    random.seed(seed)
    np.random.seed(seed)

    # 2. Environment variables
    os.environ['PYTHONHASHSEED'] = str(seed)

    # 3. PyTorch CPU
    torch.manual_seed(seed)
    torch.set_num_threads(1)

    # 4. PyTorch CUDA (conditional setting)
    cuda_available = torch.cuda.is_available()
    if use_cuda and cuda_available:
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        # cuDNN settings
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic

        # Force deterministic algorithms
        if deterministic:
            torch.use_deterministic_algorithms(True)
    else:
        # CPU mode
        if cuda_available:
            torch.backends.cudnn.enabled = False
        print("⚠️ Running in CPU mode, some optimizations disabled")

    print(f"✅ Seeds locked (CUDA: {use_cuda and cuda_available})")
