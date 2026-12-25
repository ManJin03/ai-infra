#include <cstdio>
#include <cuda_runtime.h>
#include <vector>

template <typename Func>
float benchmark(Func func, const int loop = 100, const int warm = 10) {
  for (int t = 0; t < warm; t++) {
    func();
  }
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);

  for (int t = 0; t < loop; t++) {
    func();
  }

  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float ms;
  cudaEventElapsedTime(&ms, start, stop);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  float avg_ms = ms / loop;
  return avg_ms;
}

template <typename T> struct DM {
  using size = std::size_t;
  T *data;
  DM(size N) { cudaMalloc(&data, N * sizeof(T)); }
  DM(T *hdata, size N) : DM(N) { copy(hdata, N); }
  void copy(T *hdata, size N) {
    cudaMemcpy(data, hdata, N * sizeof(T), cudaMemcpyHostToDevice);
  }
  void copyback(T *hdata, size N) {
    cudaMemcpy(hdata, data, N * sizeof(T), cudaMemcpyDeviceToHost);
  }
  DM(DM &&) = delete;
  ~DM() { cudaFree(data); }
};
using HMF = std::vector<float>;
using DMF = DM<float>;