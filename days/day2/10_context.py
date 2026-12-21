import time


class Timer :
    def __init__(self, name) :
        self.name = name

    def __enter__(self) :
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback) :
        self.end = time.perf_counter()
        print(f"function \"{self.name}\" count", self.end - self.start, "seconds")


with Timer("test") :
    time.sleep(2)
