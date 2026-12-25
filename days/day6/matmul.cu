#include <chrono>
#include <cstdio>

__global__ void matmul_1d(const float *A, const float *B, float *C, int M,
                          int N, int K) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int row = idx / N;
  int col = idx % N;
  // 边界检查
  if (idx >= M * N)
    return;
  // 计算对应元素
  float sum = 0.0f;
  for (int k = 0; k < K; k++) {
    sum += A[row * K + k] * B[k * N + col];
  }
  // 写入结果
  C[row * N + col] = sum;
}

__global__ void matmul_2d(const float *A, const float *B, float *C, int M,
                          int N, int K) {

  int col = blockIdx.y * blockDim.y + threadIdx.y;
  int row = blockIdx.x * blockDim.x + threadIdx.x;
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

void test_cpu(const float *A, const float *B, float *C, int M, int N, int K) {
  auto f = [&] {
    for (int i = 0; i < M; i++) {
      for (int j = 0; j < N; j++) {
        float &t = C[i * N + j];
        t = 0;
        for (int k = 0; k < K; k++) {
          t += A[i * K + k] * B[k * N + j];
        }
      }
    }
  };
  for (int t = 0; t < 3; t++) {
    f();
  }
  const int count = 10;
  auto start = std::chrono::steady_clock::now();

  for (int t = 0; t < count; t++) {
    f();
  }

  auto end = std::chrono::steady_clock::now();
  std::chrono::duration<double, std::milli> elapsed_seconds = end - start;
  printf("CPU matmul1d addition took: %f ms\n",
         elapsed_seconds.count() / float(count));
}

void test_gpu_1d(const float *A, const float *B, float *C, int M, int N, int K,
                 int bsize = 4) {
  float *d_A, *d_B, *d_C;
  cudaMalloc(&d_A, M * K * sizeof(float));
  cudaMalloc(&d_B, K * N * sizeof(float));
  cudaMalloc(&d_C, M * N * sizeof(float));
  cudaMemcpy(d_A, A, M * K * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_B, B, K * N * sizeof(float), cudaMemcpyHostToDevice);
  int blockdim = bsize * bsize;
  int griddim = (M * N + blockdim - 1) / blockdim;
  auto f = [&] { matmul_1d<<<griddim, blockdim>>>(d_A, d_B, d_C, M, N, K); };
  for (int t = 0; t < 3; t++) {
    f();
  }
  const int count = 10;
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);

  for (int t = 0; t < count; t++) {
    f();
  }

  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float ms;
  cudaEventElapsedTime(&ms, start, stop);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  double avg_ms = ms / count;
  double gflops = 2.0 * M * N * K / (avg_ms * 1e6);
  printf("GPU matmul1d addition took: %f ms, %f gflops\n", ms / float(count),
         gflops);
  cudaFree(d_A);
  cudaFree(d_B);
  cudaFree(d_C);
}

void test_gpu_2d(const float *A, const float *B, float *C, int M, int N, int K,
                 int bsize = 4) {
  float *d_A, *d_B, *d_C;
  cudaMalloc(&d_A, M * K * sizeof(float));
  cudaMalloc(&d_B, K * N * sizeof(float));
  cudaMalloc(&d_C, M * N * sizeof(float));
  cudaMemcpy(d_A, A, M * K * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_B, B, K * N * sizeof(float), cudaMemcpyHostToDevice);
  dim3 blockdim(bsize, bsize);
  dim3 griddim((N + blockdim.x - 1) / blockdim.x,
               (M + blockdim.y - 1) / blockdim.y);
  auto f = [&] { matmul_2d<<<griddim, blockdim>>>(d_A, d_B, d_C, M, N, K); };
  for (int t = 0; t < 3; t++) {
    f();
  }
  const int count = 10;
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);

  for (int t = 0; t < count; t++) {
    f();
  }

  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float ms;
  cudaEventElapsedTime(&ms, start, stop);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  double avg_ms = ms / count;
  double gflops = 2.0 * M * N * K / (avg_ms * 1e6);
  printf("GPU matmul2d addition took: %f ms, %f gflops\n", ms / float(count),
         gflops);

  cudaFree(d_A);
  cudaFree(d_B);
  cudaFree(d_C);
}

void test_gpu(const float *A, const float *B, int n, dim3 blockdim) {
  float *d_A, *d_B, *d_C;
  int M = n, N = n, K = n;
  cudaMalloc(&d_A, M * K * sizeof(float));
  cudaMalloc(&d_B, K * N * sizeof(float));
  cudaMalloc(&d_C, M * N * sizeof(float));
  cudaMemcpy(d_A, A, M * K * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_B, B, K * N * sizeof(float), cudaMemcpyHostToDevice);
  dim3 griddim((N + blockdim.x - 1) / blockdim.x,
               (M + blockdim.y - 1) / blockdim.y);
  auto f = [&] { matmul_2d<<<griddim, blockdim>>>(d_A, d_B, d_C, M, N, K); };
  for (int t = 0; t < 10; t++) {
    f();
  }
  const int count = 100;
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);

  for (int t = 0; t < count; t++) {
    f();
  }

  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float ms;
  cudaEventElapsedTime(&ms, start, stop);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  double avg_ms = ms / count;
  double gflops = 2.0 * M * N * K / (avg_ms * 1e6);
  printf("GPU matmul2d addition took: %f ms, %f gflops\n", ms / float(count),
         gflops);

  cudaFree(d_A);
  cudaFree(d_B);
  cudaFree(d_C);
}
struct MEM {
  float *A, *B, *C;
  int M;
  int K;
  int N;
  MEM(int n) {
    M = n;
    K = n;
    N = n;
    A = (float *)malloc(M * K * sizeof(float));
    B = (float *)malloc(K * N * sizeof(float));
    C = (float *)malloc(M * N * sizeof(float));
    for (int i = 0; i < M * K; i++) {
      A[i] = i % 17;
    }
    for (int i = 0; i < K * N; i++) {
      B[i] = i % 13;
    }
  }
  ~MEM() {
    free(A);
    free(B);
    free(C);
  }
};
void test(int n) {
  float *A, *B, *C;
  int M = n;
  int K = n;
  int N = n;
  A = (float *)malloc(M * K * sizeof(float));
  B = (float *)malloc(K * N * sizeof(float));
  C = (float *)malloc(M * N * sizeof(float));
  for (int i = 0; i < M * K; i++) {
    A[i] = i % 17;
  }
  for (int i = 0; i < K * N; i++) {
    B[i] = i % 13;
  }
  printf("\nTesting cube addition with n = %d\n", n);
  test_cpu(A, B, C, M, N, K);
  test_gpu_1d(A, B, C, M, N, K);
  test_gpu_2d(A, B, C, M, N, K);
  free(A);
  free(B);
  free(C);
}
void test1() {
  float *A, *B, *C;
  int M = 37;
  int K = 29;
  int N = 53;
  A = (float *)malloc(M * K * sizeof(float));
  B = (float *)malloc(K * N * sizeof(float));
  C = (float *)malloc(M * N * sizeof(float));
  float *d_A, *d_B, *d_C;
  cudaMalloc(&d_A, M * K * sizeof(float));
  cudaMalloc(&d_B, K * N * sizeof(float));
  cudaMalloc(&d_C, M * N * sizeof(float));
  for (int i = 0; i < M * K; i++) {
    A[i] = i % 17;
  }
  for (int i = 0; i < K * N; i++) {
    B[i] = i % 13;
  }
  cudaMemcpy(d_A, A, M * K * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_B, B, K * N * sizeof(float), cudaMemcpyHostToDevice);
  dim3 blockdim(4, 4);
  dim3 griddim((N + blockdim.x - 1) / blockdim.x,
               (M + blockdim.y - 1) / blockdim.y);
  auto f = [&] { matmul_2d<<<griddim, blockdim>>>(d_A, d_B, d_C, M, N, K); };
  f();
  cudaMemcpy(C, d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost);
  for (int i = 0; i < M; i++) {
    for (int j = 0; j < N; j++) {
      float t = C[i * N + j];
      for (int k = 0; k < K; k++) {
        t -= A[i * K + k] * B[k * N + j];
      }
      if (t != 0) {
        printf("error at %d,%d", i, j);
      }
    }
  }
  printf("test down\n");
  cudaFree(d_A);
  cudaFree(d_B);
  cudaFree(d_C);

  free(A);
  free(B);
  free(C);
}
void test2(int n) {
  MEM mem(1024);
  printf("\nTesting block = %d x %d\n", n, n);
  test_gpu_1d(mem.A, mem.B, mem.C, mem.M, mem.N, mem.K, n);
  test_gpu_2d(mem.A, mem.B, mem.C, mem.M, mem.N, mem.K, n);
}
void test3(int n) {
  MEM mem(1024);
  for (int i = 1; i <= n; i *= 2) {
    dim3 blockdim(n / i, i);
    printf("\nTesting block = %d x %d\n", n / i, i);
    test_gpu(mem.A, mem.B, mem.N, blockdim);
  }
}
int main() { test3(256); }