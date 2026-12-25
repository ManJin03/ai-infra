#include <chrono>
#include <cstdio>
#include <cuda_runtime.h>

__global__ void vector_add(const float *a, const float *b, float *c, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    c[idx] = a[idx] + b[idx];
  }
}

void test_cpu(const float *a, const float *b, float *c, int n) {
  auto f = [&] {
    for (int i = 0; i < n; i++) {
      c[i] = a[i] + b[i];
    }
  };
  for (int t = 0; t < 10; t++) {
    f();
  }

  auto start = std::chrono::steady_clock::now();

  for (int t = 0; t < 100; t++) {
    f();
  }

  auto end = std::chrono::steady_clock::now();
  std::chrono::duration<double, std::milli> elapsed_seconds = end - start;
  printf("CPU vector addition took: %f ms\n", elapsed_seconds.count() / 100.0);
}

void test_gpu(const float *a, const float *b, float *c, int n) {
  float *da, *db, *dc;
  cudaMalloc(&da, n * sizeof(float));
  cudaMalloc(&db, n * sizeof(float));
  cudaMalloc(&dc, n * sizeof(float));
  cudaMemcpy(da, a, n * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(db, b, n * sizeof(float), cudaMemcpyHostToDevice);
  const int blockdim = 256;
  const int griddim = (n + blockdim - 1) / blockdim;
  auto f = [&] { vector_add<<<griddim, blockdim>>>(da, db, dc, n); };
  for (int t = 0; t < 10; t++) {
    f();
  }

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);

  for (int t = 0; t < 100; t++) {
    f();
  }

  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float ms;
  cudaEventElapsedTime(&ms, start, stop);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  printf("GPU vector addition took: %f ms\n", ms / 100.0);

  cudaFree(da);
  cudaFree(db);
  cudaFree(dc);
}

void test_gpu_transfer(const float *a, const float *b, float *c, int n) {
  float *da, *db, *dc;
  cudaMalloc(&da, n * sizeof(float));
  cudaMalloc(&db, n * sizeof(float));
  cudaMalloc(&dc, n * sizeof(float));
  const int blockdim = 256;
  const int griddim = (n + blockdim - 1) / blockdim;
  auto f = [&] {
    cudaMemcpy(da, a, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(db, b, n * sizeof(float), cudaMemcpyHostToDevice);
    vector_add<<<griddim, blockdim>>>(da, db, dc, n);
    cudaMemcpy(c, dc, n * sizeof(float), cudaMemcpyDeviceToHost);
  };
  for (int t = 0; t < 10; t++) {
    f();
  }

  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();

  for (int t = 0; t < 100; t++) {
    f();
  }

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  std::chrono::duration<double, std::milli> elapsed_seconds = end - start;
  printf("GTF vector addition took: %f ms\n", elapsed_seconds.count() / 100.0);

  cudaFree(da);
  cudaFree(db);
  cudaFree(dc);
}

void test(int n) {
  float *ha, *hb, *hc;
  ha = (float *)malloc(n * sizeof(float));
  hb = (float *)malloc(n * sizeof(float));
  hc = (float *)malloc(n * sizeof(float));

  for (int i = 0; i < n; i++) {
    ha[i] = i;
    hb[i] = i * 2;
  }
  printf("\nTesting vector addition with n = %d\n", n);
  test_cpu(ha, hb, hc, n);
  test_gpu(ha, hb, hc, n);
  test_gpu_transfer(ha, hb, hc, n);

  free(ha);
  free(hb);
  free(hc);
}
int main() {
  int n[] = {1'000, 10'000, 100'000, 1'000'000, 10'000'000};
  for (int i = 0; i < 5; i++) {
    test(n[i]);
  }
}