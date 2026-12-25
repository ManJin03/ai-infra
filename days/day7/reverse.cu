#include <cstdio>
#include <cuda_runtime.h>

constexpr int blocksize = 2;
__global__ void reverse(const float *A, float *B, int N) {
  int idx = blockDim.x * blockIdx.x + threadIdx.x;
  if (idx >= N) {
    return;
  }
  __shared__ float data[blocksize];
  int tid = threadIdx.x;
  data[tid] = A[idx];
  printf("%p\n", (void *)data);
  __syncthreads();
  int baseidx = blockDim.x * blockIdx.x;
  B[baseidx + blocksize - 1 - tid] = data[tid];
}

int main() {
  constexpr int n = 200;
  float *a, *b;
  a = (float *)malloc(n * sizeof(float));
  b = (float *)malloc(n * sizeof(float));
  for (int i = 0; i < n; i++) {
    a[i] = i;
  }
  float *da, *db;
  cudaMalloc(&da, n * sizeof(float));
  cudaMalloc(&db, n * sizeof(float));
  cudaMemcpy(da, a, n * sizeof(float), cudaMemcpyHostToDevice);
  reverse<<<n / blocksize, blocksize>>>(da, db, n);
  cudaMemcpy(b, db, n * sizeof(float), cudaMemcpyDeviceToHost);
  for (int i = 0; i < n; i++) {
    printf("%f ", b[i]);
  }
  free(a);
  free(b);
  cudaFree(da);
  cudaFree(db);
}