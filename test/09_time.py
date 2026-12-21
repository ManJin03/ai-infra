import time
from functools import wraps


def timer(func) :
    @wraps(func)
    def wrapper(*args, **kwargs) :
        start = time.perf_counter()

        result = func(*args, **kwargs)

        end = time.perf_counter()

        print(f"function \"{func.__name__}\" count", end - start, "seconds")

        return result

    return wrapper


@timer
def add(a, b) :
    time.sleep(1)
    return a + b


print(add(1, 2))
