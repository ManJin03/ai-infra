#include "../tools.cu"
#include <cstdio>
#include <cuda_runtime.h>
#include <unistd.h>

constexpr int N = 4096;
constexpr int TILE = 16;
dim3 blockdim(TILE, TILE);
dim3 griddim((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);

__global__ void copy(const float *A, float *B, int N) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x < N && y < N)
    B[y * N + x] = A[y * N + x];
}

__global__ void transpose(const float *A, float *B, int N) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < N && y < N)
    B[x * N + y] = A[y * N + x];
}

__device__ int swizzle(int row, int col) {
  return row * 16 + (col ^ (row & 14));
}

__global__ void transpose_shared(const float *A, float *B, int N) {
  int tx = threadIdx.x;
  int ty = threadIdx.y;
  int basex = blockIdx.x * blockDim.x;
  int basey = blockIdx.y * blockDim.y;
  int x = basex + tx;
  int y = basey + ty;
  __shared__ float tile[TILE * TILE];
  if (x < N && y < N) {
    tile[swizzle(ty, tx)] = A[y * N + x];
  }
  __syncthreads();
  int nx = basey + tx;
  int ny = basex + ty;
  if (nx < N && ny < N) {
    B[ny * N + nx] = tile[swizzle(tx, ty)];
  }
}
int main() {
  HMF A(N * N);
  for (int i = 0; i < N * N; i++) {
    A[i] = i;
  }
  DMF da(A.data(), N * N);
  DMF db(N * N);
  auto f = [&] { copy<<<griddim, blockdim>>>(da.data, db.data, N); };
  auto ms = benchmark(f);
  float bandwidth = 2.0 * N * N * sizeof(float) / (ms * 1e6);
  printf("N=%d,TILE=%d,copy count %f ms,%f GB/s\n", N, TILE, ms, bandwidth);
  auto t = [&] {
    transpose_shared<<<griddim, blockdim>>>(da.data, db.data, N);
  };
  ms = benchmark(t);
  bandwidth = 2.0 * N * N * sizeof(float) / (ms * 1e6);
  printf("N=%d,TILE=%d,transpose count %f ms,%f GB/s\n", N, TILE, ms,
         bandwidth);
}