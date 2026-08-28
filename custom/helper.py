import time
import torch
import sys,os
import time
import torch

class Timer:
    # with Timer('task_name')
    def __init__(self, msg=""):
        self.msg = msg
        self.start_time = 0.0
        self.cost = 0.0  # save the elapsed time for this run, readable externally

    def __enter__(self):
        # synchronize GPU to ensure accurate timing
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.start_time = time.time()
        return self  # key:supports t = Timer() with t as tt:

    def __exit__(self, exc_type, exc_val, exc_tb):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.cost = time.time() - self.start_time
        # remove \r to avoid disturbing progress bar;optionally disable print
        if self.msg:
            print(f"[Timer] {self.msg} cost: {self.cost:.3f} s")

class IOStream:
    def __init__(self, log_file_path):
        # split logs folder
        self.log_dir = os.path.dirname(log_file_path)
        # automatically create the folder if it doesn't exist, recursively generate multi-level directories
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir, exist_ok=True)
        # open the log in append mode,use utf-8 coding to prevent Chinese garbled code
        self.f = open(log_file_path, "a", encoding="utf-8")

    def cprint(self, text):
        # console output
        print(text)
        # write to the log and flush the buffer so logs aren't lost on power failure
        self.f.write(f"{text}\n")
        self.f.flush()

    def close(self):
        # release the file handle when the program ends
        if self.f is not None:
            self.f.close()