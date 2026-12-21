import time, logging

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
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback) :
        self.end = time.perf_counter()
        logging.info(f"end {self.name}")
        logging.info(f"function \"{self.name}\" count {self.end - self.start} seconds")


with Timer("test") :
    time.sleep(1)
