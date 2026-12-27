// Minimal runtime kernel launch benchmark for CUDA_MODULE_LOADING LAZY/EAGER.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <unistd.h>

__global__ void touch_kernel(int* p) {
  if (threadIdx.x == 0 && blockIdx.x == 0) *p = 42;
}

static uint64_t wall_ns() {
  struct timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}
static uint64_t mono_ns() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}
static void mark(const char* path, const char* phase, const char* detail = "") {
  FILE* f = std::fopen(path, "a");
  if (f) {
    std::fprintf(f, "{\"phase\":\"%s\",\"wall_ns\":%llu,\"mono_ns\":%llu,\"detail\":\"%s\"}\n",
                 phase, (unsigned long long)wall_ns(), (unsigned long long)mono_ns(), detail);
    std::fclose(f);
  }
  std::printf("PHASE %s %s\n", phase, detail);
  std::fflush(stdout);
}
static void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "CUDA error %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
  }
}

int main(int argc, char** argv) {
  const char* marker_path = argc > 1 ? argv[1] : "/tmp/module_bench_markers.jsonl";
  const char* loading = std::getenv("CUDA_MODULE_LOADING");
  mark(marker_path, "process_start", loading ? loading : "default");
  check(cudaSetDevice(0), "cudaSetDevice");
  mark(marker_path, "context_ready", loading ? loading : "default");
  usleep(1500000);
  int* p = nullptr;
  check(cudaMalloc(&p, 4096), "cudaMalloc");
  mark(marker_path, "before_kernel_launch", loading ? loading : "default");
  touch_kernel<<<1, 32>>>(p);
  check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
  mark(marker_path, "after_kernel_launch", loading ? loading : "default");
  usleep(1500000);
  check(cudaFree(p), "cudaFree");
  mark(marker_path, "process_exit", loading ? loading : "default");
  usleep(500000);
  return 0;
}
