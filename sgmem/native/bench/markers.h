#pragma once
#include <cuda.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <unistd.h>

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
static void check(CUresult r, const char* what) {
  if (r != CUDA_SUCCESS) {
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    std::fprintf(stderr, "CUDA error %s: %d (%s)\n", what, (int)r, s ? s : "?");
    std::exit(2);
  }
}

