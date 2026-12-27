#include "markers.h"

int main(int argc, char** argv) {
  const char* marker_path = argc > 1 ? argv[1] : "/tmp/context_bench_markers.jsonl";
  int nstreams = argc > 2 ? std::atoi(argv[2]) : 8;
  mark(marker_path, "process_start");
  CUdevice dev;
  CUcontext ctx;
  check(cuInit(0), "cuInit");
  mark(marker_path, "driver_init");
  usleep(1000000);
  check(cuDeviceGet(&dev, 0), "cuDeviceGet");
  check(cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain");
  check(cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
  mark(marker_path, "context_ready", "primary_context_retained");
  usleep(1500000);
  CUstream streams[64];
  CUevent events[64];
  if (nstreams > 64) nstreams = 64;
  for (int i = 0; i < nstreams; ++i) {
    check(cuStreamCreate(&streams[i], CU_STREAM_DEFAULT), "cuStreamCreate");
    check(cuEventCreate(&events[i], CU_EVENT_DEFAULT), "cuEventCreate");
  }
  char detail[128];
  std::snprintf(detail, sizeof(detail), "streams=%d events=%d", nstreams, nstreams);
  mark(marker_path, "stream_event_ready", detail);
  usleep(1500000);
  for (int i = 0; i < nstreams; ++i) {
    check(cuStreamDestroy(streams[i]), "cuStreamDestroy");
    check(cuEventDestroy(events[i]), "cuEventDestroy");
  }
  mark(marker_path, "stream_event_destroyed");
  usleep(500000);
  check(cuCtxSetCurrent(nullptr), "cuCtxSetCurrent(null)");
  check(cuDevicePrimaryCtxRelease(dev), "cuDevicePrimaryCtxRelease");
  mark(marker_path, "context_released");
  usleep(500000);
  mark(marker_path, "process_exit");
  return 0;
}
