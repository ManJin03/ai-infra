#include "../tools.cu"

template <int TILE>
__global__ void matmul_shared(const float *A, const float *B, float *C, int N) {
  __shared__ float As[TILE][TILE];
  __shared__ float Bs[TILE][TILE];

  int tx = threadIdx.x;
  int ty = threadIdx.y;

  int row = blockIdx.y * TILE + ty;
  int col = blockIdx.x * TILE + tx;

  float sum = 0;

  for (int t = 0; t < N / TILE; t++) {

    // TODO 1: 每个线程加载一个 A 元素和一个 B 元素
    As[ty][tx] = A[row * N + tx + t * TILE];
    Bs[ty][tx] = B[(t * TILE + ty) * N + col];
    __syncthreads();

    // TODO 2: 利用共享内存计算部分矩阵乘法
    for (int i = 0; i < TILE; i++) {
      sum += As[ty][i] * Bs[i][tx];
    }
    __syncthreads();
  }

  C[row * N + col] = sum;
}

__global__ void matmul_2d(const float *A, const float *B, float *C, int M,
                          int N, int K) {

  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  // 边界检查
  if (row >= M || col >= N)
    return;
  // 计算对应元素
  float sum = 0.0f;
  for (int k = 0; k < K; k++) {
    sum += A[row * K + k] * B[k * N + col];
  }
  // 写入结果
  C[row * N + col] = sum;
}

int main() {
  constexpr int N = 1024;
  constexpr int TILE = 32;
  printf("N=%d,TILE=%d\n", N, TILE);
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, 0);

  int blocks;

  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, matmul_shared<TILE>,
                                                TILE * TILE, 0);

  int threads = blocks * TILE * TILE;
  int warps = threads / prop.warpSize;

  double occupancy = 100.0 * threads / prop.maxThreadsPerMultiProcessor;

  printf("SM count: %d\n", prop.multiProcessorCount);
  printf("Max threads per SM: %d\n", prop.maxThreadsPerMultiProcessor);
  printf("Active blocks per SM: %d\n", blocks);
  printf("Active warps per SM: %d\n", warps);
  printf("Occupancy: %.2f%%\n", occupancy);

  dim3 blockdim(TILE, TILE);
  dim3 griddim((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);
  DMF da(N * N), db(N * N), dc(N * N);

  auto matnorm = [&] {
    matmul_2d<<<griddim, blockdim>>>(da.data, db.data, dc.data, N, N, N);
  };
  auto ms = benchmark(matnorm);
  double gflops = 2.0 * N * N * N / (ms * 1e6);
  printf("matmul normal count %f ms,%lf GB/s\n", ms, gflops);

  auto matshar = [&] {
    matmul_shared<TILE><<<griddim, blockdim>>>(da.data, db.data, dc.data, N);
  };
  ms = benchmark(matshar);
  gflops = 2.0 * N * N * N / (ms * 1e6);
  printf("matmul shared count %f ms,%lf GB/s\n", ms, gflops);
}