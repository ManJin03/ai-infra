#include <cstdio>
#include <cuda_runtime.h>

__global__ void hello() {
  int global_id = blockIdx.x * blockDim.x + threadIdx.x;
  printf("Hello from GPU! Block: %u, Thread: %u, Value: %u\n", blockIdx.x,
         threadIdx.x, global_id);
}

int main() {
  printf("Hello from CPU!\n");

  hello<<<3, 5>>>();

  cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    printf("CUDA error: %s\n", cudaGetErrorString(err));
    return 1;
  }

  return 0;
}