// Controlled changes in an isolated context. Measurements stay diagnostic.
#include "markers.h"

#define CALL(expr) check((expr), #expr)

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  CUdevice dev;
  CUcontext ctx;
  mark(argv[1], "process_start");
  CALL(cuInit(0));
  CALL(cuDeviceGet(&dev, 0));
  CALL(cuDevicePrimaryCtxRetain(&ctx, dev));
  CALL(cuCtxSetCurrent(ctx));
  CUstream stream;
  CALL(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
  auto phase = [&](const char* name) {
    CALL(cuCtxSynchronize());
    mark(argv[1], name);
    usleep(800000);
  };
  phase("context_ready");
  CUstream streams[64];
  for (auto& s : streams) CALL(cuStreamCreate(&s, CU_STREAM_NON_BLOCKING));
  phase("streams_created");
  for (auto s : streams) CALL(cuStreamDestroy(s));
  phase("streams_destroyed");

  CUmodule module;
  CUfunction kernel;
  const char* ptx = ".version 7.0\n.target sm_70\n.address_size 64\n"
                    ".visible .entry noop() { ret; }\n";
  CALL(cuModuleLoadData(&module, ptx));
  phase("module_loaded");
  CALL(cuModuleGetFunction(&kernel, module, "noop"));
  CALL(cuLaunchKernel(kernel, 1, 1, 1, 1, 1, 1, 0, stream, nullptr, nullptr));
  phase("kernel_launched");
  CALL(cuModuleUnload(module));
  phase("module_unloaded");

  CUgraph graph;
  CUgraphNode node;
  CUgraphExec exec;
  CALL(cuGraphCreate(&graph, 0));
  CALL(cuGraphAddEmptyNode(&node, graph, nullptr, 0));
  phase("graph_created");
  CALL(cuGraphInstantiateWithFlags(&exec, graph, 0));
  phase("graph_instantiated");
  CALL(cuGraphLaunch(exec, stream));
  phase("graph_launched");
  CALL(cuGraphExecDestroy(exec));
  phase("exec_destroyed");
  CALL(cuGraphDestroy(graph));
  phase("graph_destroyed");

  CUmemoryPool pool;
  CALL(cuDeviceGetDefaultMemPool(&pool, dev));
  uint64_t threshold = UINT64_MAX;
  CALL(cuMemPoolSetAttribute(pool, CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &threshold));
  auto pool_phase = [&](const char* name) {
    CALL(cuStreamSynchronize(stream));
    uint64_t reserved = 0, used = 0;
    CALL(cuMemPoolGetAttribute(pool, CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT, &reserved));
    CALL(cuMemPoolGetAttribute(pool, CU_MEMPOOL_ATTR_USED_MEM_CURRENT, &used));
    char detail[128];
    std::snprintf(detail, sizeof(detail), "reserved=%llu used=%llu",
                  (unsigned long long)reserved, (unsigned long long)used);
    mark(argv[1], name, detail);
    usleep(800000);
  };
  CUdeviceptr ptr;
  pool_phase("pool_empty");
  CALL(cuMemAllocFromPoolAsync(&ptr, 16 << 20, pool, stream));
  pool_phase("pool_allocated");
  CALL(cuMemFreeAsync(ptr, stream));
  pool_phase("pool_cached");
  CALL(cuMemPoolTrimTo(pool, 0));
  pool_phase("pool_trimmed");
  CALL(cuStreamDestroy(stream));
  CALL(cuCtxSetCurrent(nullptr));
  CALL(cuDevicePrimaryCtxRelease(dev));
  mark(argv[1], "process_exit");
}
