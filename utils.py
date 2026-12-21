import time, logging
from functools import wraps

import torch

logging.basicConfig(
    level = logging.INFO,
    format = "%(asctime)s [%(levelname)s] %(message)s",
    handlers = [logging.FileHandler("train.log"),
                logging.StreamHandler()]
)


class Timer :
    def __init__(self, name) :
        self.name = name

    def __enter__(self) :
        logging.info(f"start {self.name}")
        torch.cuda.synchronize()
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback) :
        torch.cuda.synchronize()
        self.end = time.perf_counter()
        logging.info(f"end {self.name}")
        logging.info(f"{self.name} finished in {(self.end - self.start):.6f} seconds")


def timer(func) :
    @wraps(func)
    def wrapper(*args, **kwargs) :
        logging.info(f"start {func.__name__}")
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        logging.info(f"end {func.__name__}")
        logging.info(f"function \"{func.__name__}\" count {(end - start):.6f} seconds")
        return result

    return wrapper
