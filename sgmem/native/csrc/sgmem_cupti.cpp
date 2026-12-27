// Native CUDA memory attribution collector for sgmem.
//
// Loaded into target processes via LD_PRELOAD (or used directly by linking).
// The constructor starts collection before Python/torch/SGLang can initialize
// CUDA. All CUPTI activity is spooled to raw/<native_PID>.jsonl; the Python
// offline builder pairs allocations/frees and performs reconciliation.
//
// Design constraints followed here:
//   * No CUDA runtime/driver calls are made inside CUPTI callbacks.
//   * No tensor references are ever retained.
//   * CUPTI activity callbacks only copy metadata and write with plain write(2).
//   * Activity source tracking is enabled for MEMORY2 records.
//   * Dropped-record counts and buffer flush state are recorded at finalize.

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <cinttypes>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dlfcn.h>
#include <execinfo.h>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <signal.h>
#include <sstream>
#include <thread>
#include <string>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cupti.h>
#include <cupti_activity.h>
#include <cupti_callbacks.h>
#include <cupti_driver_cbid.h>
#include <cupti_runtime_cbid.h>

// cuBLAS hooks are resolved dynamically to avoid hard-linking libcublas.
#include <cublas_v2.h>
#include <cublasLt.h>
#if CUDA_VERSION >= 13000
using PoolActivity = CUpti_ActivityMemoryPool3;
#else
using PoolActivity = CUpti_ActivityMemoryPool2;
#endif

// ---------------------------------------------------------------------------
// Small utilities (no CUDA calls)
// ---------------------------------------------------------------------------
namespace {

constexpr size_t kActivityBufferSize = 4 * 1024 * 1024;
constexpr size_t kMaxPreallocatedBuffers = 8;
constexpr size_t kOutputFlushThreshold = 256 * 1024;
constexpr int kMaxStackFrames = 24;

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

std::string json_string(const std::string& s) {
  return "\"" + json_escape(s) + "\"";
}

std::string hex_u64(uint64_t v) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "0x%016" PRIx64, v);
  return std::string(buf);
}

std::string hex_bytes(const void* p, size_t n) {
  if (!p || n == 0) return "";
  const unsigned char* b = static_cast<const unsigned char*>(p);
  static const char* kHex = "0123456789abcdef";
  std::string out;
  out.resize(n * 2);
  for (size_t i = 0; i < n; ++i) {
    out[2 * i] = kHex[b[i] >> 4];
    out[2 * i + 1] = kHex[b[i] & 0xf];
  }
  return out;
}

uint64_t now_wall_ns() {
  struct timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + ts.tv_nsec;
}

uint64_t now_mono_ns() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + ts.tv_nsec;
}

long gettid_fast() {
  static thread_local long cached = 0;
  if (!cached) cached = static_cast<long>(syscall(SYS_gettid));
  return cached;
}

std::string read_file_trimmed(const char* path, size_t max_len = 4096) {
  int fd = ::open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) return "";
  char buf[4096];
  size_t n = static_cast<size_t>(::read(fd, buf, std::min(sizeof(buf) - 1, max_len)));
  ::close(fd);
  if (n == 0) return "";
  while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == '\0')) --n;
  return std::string(buf, n);
}

const char* cupti_result_name(CUptiResult r) {
  const char* s = nullptr;
  if (cuptiGetResultString(r, &s) == CUPTI_SUCCESS && s) return s;
  return "unknown";
}

std::string basename_of(const std::string& path) {
  auto pos = path.find_last_of('/');
  if (pos == std::string::npos) return path;
  return path.substr(pos + 1);
}

std::string env_or_empty(const char* key) {
  const char* v = std::getenv(key);
  return v ? std::string(v) : std::string();
}

bool env_truthy(const char* key, bool default_value = false) {
  const char* v = std::getenv(key);
  if (!v || !*v) return default_value;
  std::string s(v);
  for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return !(s == "0" || s == "false" || s == "no" || s == "off");
}

// ---------------------------------------------------------------------------
// Collector globals
// ---------------------------------------------------------------------------
struct ApiMeta {
  std::string api;
  std::string stack_json;  // JSON array literal
  std::string scope;
  long tid = 0;
  uint32_t domain = 0;
  uint32_t result = 0;
  bool has_result = false;
  int64_t wall_ns = 0;
  int64_t mono_ns = 0;
};

struct BufferSlot {
  uint8_t* ptr = nullptr;
  size_t size = kActivityBufferSize;
};

struct CollectorState {
  std::atomic<bool> started{false};
  std::atomic<bool> stopping{false};
  std::atomic<bool> finalized{false};
  bool enabled = false;
  bool stacks = true;
  bool alloc_source = true;
  bool api_trace = true;

  pid_t pid = 0;
  int log_fd = -1;
  std::string out_dir;
  std::string raw_dir;
  std::string log_path;

  std::mutex out_mtx;
  std::string out_buf;

  std::mutex meta_mtx;
  // key = (domain << 32) | correlation_id ; domain = CUPTI_CB_DOMAIN_DRIVER_API/RUNTIME_API
  std::unordered_map<uint64_t, ApiMeta> api_meta;

  std::mutex cbname_mtx;
  std::unordered_map<uint32_t, std::string> driver_names;
  std::unordered_map<uint32_t, std::string> runtime_names;

  std::mutex pool_mtx;
  std::vector<BufferSlot> free_buffers;
  std::atomic<int> buffers_requested{0};
  std::atomic<int> buffers_completed{0};
  std::atomic<int> buffers_allocated{0};

  std::mutex rank_mtx;
  uint64_t rank_map_mtime_ns = 0;
  std::unordered_map<int, int> rank_map;
  int env_tp_rank = -1;

  std::mutex scope_mtx;
  std::string current_scope = "unscoped";

  CUpti_SubscriberHandle subscriber = nullptr;
  bool subscribed = false;
  bool activity_registered = false;
  uint32_t cupti_version = 0;
  uint64_t start_wall_ns = 0;
  uint64_t start_mono_ns = 0;
  uint64_t start_cupti_ts = 0;
  bool start_cupti_ts_ok = false;

  std::atomic<uint64_t> activity_records{0};
  std::atomic<uint64_t> memory_records{0};
  std::atomic<uint64_t> pool_records{0};
  std::atomic<uint64_t> context_records{0};
  std::atomic<uint64_t> external_records{0};
  std::atomic<uint64_t> api_records_total{0};
  std::atomic<uint64_t> api_records_written{0};
  std::atomic<uint64_t> other_records{0};
  std::atomic<uint64_t> dropped_records_total{0};
  std::atomic<uint64_t> flush_count{0};
  std::atomic<uint64_t> callback_api_events{0};
  std::atomic<uint64_t> callback_resource_events{0};
  std::atomic<uint64_t> cublas_events{0};
  std::atomic<uint64_t> scope_events{0};
  std::atomic<uint64_t> writes{0};
  std::atomic<uint64_t> write_bytes{0};

  std::mutex counts_mtx;
  std::unordered_map<uint32_t, uint64_t> driver_cbid_counts;
  std::unordered_map<uint32_t, uint64_t> runtime_cbid_counts;
  int64_t calibration_offset_ns = 0;
  bool calibration_ok = false;
};

CollectorState* g_state = nullptr;
std::mutex g_start_mtx;

// ---------------------------------------------------------------------------
// Output writer
// ---------------------------------------------------------------------------
void flush_output_locked(CollectorState* st, bool force) {
  if (!st || st->log_fd < 0) return;
  if (st->out_buf.empty()) return;
  if (!force && st->out_buf.size() < kOutputFlushThreshold) return;
  const char* p = st->out_buf.data();
  size_t left = st->out_buf.size();
  while (left > 0) {
    ssize_t n = ::write(st->log_fd, p, left);
    if (n <= 0) {
      if (errno == EINTR) continue;
      break;
    }
    p += n;
    left -= static_cast<size_t>(n);
    st->write_bytes.fetch_add(static_cast<uint64_t>(n), std::memory_order_relaxed);
  }
  st->writes.fetch_add(1, std::memory_order_relaxed);
  st->out_buf.clear();
}

void emit_line(const std::string& line) {
  CollectorState* st = g_state;
  if (!st || st->log_fd < 0) return;
  std::lock_guard<std::mutex> lock(st->out_mtx);
  st->out_buf.append(line);
  st->out_buf.push_back('\n');
  if (st->out_buf.size() >= kOutputFlushThreshold) flush_output_locked(st, false);
}

std::string stack_frames_json(std::string* symbols_out = nullptr) {
  std::vector<std::string> parts;
  if (g_state && g_state->stacks) {
    void* frames[kMaxStackFrames];
    int n = backtrace(frames, kMaxStackFrames);
    bool started = false;
    for (int i = 0; i < n; ++i) {
      Dl_info info;
      char buf[512];
      std::string module_name;
      if (dladdr(frames[i], &info) && info.dli_fname) {
        module_name = basename_of(info.dli_fname);
        if (!started &&
            (module_name == "libsgmem_cupti.so" || module_name == "libcupti.so" ||
             module_name.rfind("libcupti.so.", 0) == 0)) {
          continue;
        }
        started = true;
        uint64_t off = info.dli_fbase
                           ? reinterpret_cast<uint64_t>(frames[i]) -
                                 reinterpret_cast<uint64_t>(info.dli_fbase)
                           : reinterpret_cast<uint64_t>(frames[i]);
        std::snprintf(buf, sizeof(buf), "%s+0x%" PRIx64, module_name.c_str(), off);
      } else {
        if (!started) continue;
        std::snprintf(buf, sizeof(buf), "0x%" PRIx64,
                      reinterpret_cast<uint64_t>(frames[i]));
      }
      parts.emplace_back(buf);
      if (parts.size() >= 16) break;
    }
  }
  std::string out = "[";
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i) out += ",";
    out += json_string(parts[i]);
  }
  out += "]";
  if (symbols_out) {
    *symbols_out = out;
  }
  return out;
}

int lookup_rank(int pid) {
  CollectorState* st = g_state;
  if (!st) return -1;
  if (st->env_tp_rank >= 0) return st->env_tp_rank;
  if (st->out_dir.empty()) return -1;
  std::lock_guard<std::mutex> lk(st->rank_mtx);
  std::string map_path = st->out_dir + "/pid_rank.tsv";
  struct stat sb;
  if (::stat(map_path.c_str(), &sb) != 0) {
    // SGLang probe writes pid_rank.tsv in the parent run directory while
    // SGMEM_CUPTI_OUT_DIR points at <run>/native.
    map_path = st->out_dir + "/../pid_rank.tsv";
    if (::stat(map_path.c_str(), &sb) != 0) return -1;
  }
  uint64_t mtime = static_cast<uint64_t>(sb.st_mtim.tv_sec) * 1000000000ull +
                   static_cast<uint64_t>(sb.st_mtim.tv_nsec);
  if (mtime != st->rank_map_mtime_ns) {
    std::ifstream in(map_path);
    std::string line;
    std::unordered_map<int, int> tmp;
    while (std::getline(in, line)) {
      if (line.empty() || line[0] == '#') continue;
      std::istringstream iss(line);
      int p = -1, r = -1;
      if (iss >> p >> r) tmp[p] = r;
    }
    st->rank_map.swap(tmp);
    st->rank_map_mtime_ns = mtime;
  }
  auto it = st->rank_map.find(pid);
  return it == st->rank_map.end() ? -1 : it->second;
}

std::string current_scope() {
  CollectorState* st = g_state;
  if (!st) return "unscoped";
  std::lock_guard<std::mutex> lk(st->scope_mtx);
  return st->current_scope;
}

std::string api_name_for(CUpti_CallbackDomain domain, uint32_t cbid) {
  CollectorState* st = g_state;
  if (!st) return "cbid_" + std::to_string(cbid);
  auto& mtx = st->cbname_mtx;
  auto& table = (domain == CUPTI_CB_DOMAIN_DRIVER_API) ? st->driver_names : st->runtime_names;
  {
    std::lock_guard<std::mutex> lk(mtx);
    auto it = table.find(cbid);
    if (it != table.end()) return it->second;
  }
  const char* name = nullptr;
  std::string result;
  if (cuptiGetCallbackName(domain, cbid, &name) == CUPTI_SUCCESS && name) {
    result = name;
  } else {
    result = "cbid_" + std::to_string(cbid);
  }
  {
    std::lock_guard<std::mutex> lk(mtx);
    table.emplace(cbid, result);
  }
  return result;
}

// ---------------------------------------------------------------------------
// Parameters formatting (called inside callbacks; no CUDA APIs)
// ---------------------------------------------------------------------------
struct ParamsParts {
  std::vector<std::string> kv;
  void add(const char* k, const std::string& raw_json_value) {
    kv.emplace_back(json_string(std::string(k)) + ":" + raw_json_value);
  }
  void add_u64(const char* k, uint64_t v) { add(k, std::to_string(v)); }
  void add_i64(const char* k, int64_t v) { add(k, std::to_string(v)); }
  void add_bool(const char* k, bool v) { add(k, v ? "true" : "false"); }
  void add_str(const char* k, const std::string& v) { add(k, json_string(v)); }
  void add_hex(const char* k, uint64_t v) { add(k, json_string(hex_u64(v))); }
  void add_hex_ptr(const char* k, const void* p) {
    add(k, json_string(hex_u64(reinterpret_cast<uint64_t>(p))));
  }
  std::string json() const {
    std::string out = "{";
    for (size_t i = 0; i < kv.size(); ++i) {
      if (i) out += ",";
      out += kv[i];
    }
    out += "}";
    return out;
  }
};

std::string pool_type_name(CUpti_ActivityMemoryPoolType t) {
  switch (t) {
    case CUPTI_ACTIVITY_MEMORY_POOL_TYPE_LOCAL: return "local";
    case CUPTI_ACTIVITY_MEMORY_POOL_TYPE_IMPORTED: return "imported";
    default: return "invalid";
  }
}
std::string pool_op_name(CUpti_ActivityMemoryPoolOperationType t) {
  switch (t) {
    case CUPTI_ACTIVITY_MEMORY_POOL_OPERATION_TYPE_CREATED: return "created";
    case CUPTI_ACTIVITY_MEMORY_POOL_OPERATION_TYPE_DESTROYED: return "destroyed";
    case CUPTI_ACTIVITY_MEMORY_POOL_OPERATION_TYPE_TRIMMED: return "trimmed";
    default: return "invalid";
  }
}

void parse_driver_params(CUpti_CallbackId cbid, const void* params, bool is_exit,
                         ParamsParts& p, bool succeeded) {
  if (!params) return;
  switch (cbid) {
    case CUPTI_DRIVER_TRACE_CBID_cuMemCreate: {
      const auto* a = static_cast<const cuMemCreate_params*>(params);
      p.add_u64("size", a->size);
      p.add_u64("flags", a->flags);
      if (a->prop) {
        p.add_u64("prop_type", static_cast<uint64_t>(a->prop->type));
        p.add_u64("requested_handle_types", static_cast<uint64_t>(a->prop->requestedHandleTypes));
        p.add_u64("location_type", static_cast<uint64_t>(a->prop->location.type));
        p.add_i64("location_id", static_cast<int64_t>(a->prop->location.id));
      }
      if (is_exit && a->handle) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "0x%016" PRIx64, static_cast<uint64_t>(*a->handle));
        p.add("handle", json_string(buf));
      }
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuMemRelease: {
      const auto* a = static_cast<const cuMemRelease_params*>(params);
      char buf[32];
      std::snprintf(buf, sizeof(buf), "0x%016" PRIx64, static_cast<uint64_t>(a->handle));
      p.add("handle", json_string(buf));
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuMemAddressReserve: {
      const auto* a = static_cast<const cuMemAddressReserve_params*>(params);
      p.add_u64("size", a->size);
      p.add_u64("alignment", a->alignment);
      p.add_hex("requested_addr", static_cast<uint64_t>(a->addr));
      p.add_u64("flags", a->flags);
      if (is_exit && a->ptr) p.add_hex("ptr", static_cast<uint64_t>(*a->ptr));
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuMemAddressFree: {
      const auto* a = static_cast<const cuMemAddressFree_params*>(params);
      p.add_hex("ptr", static_cast<uint64_t>(a->ptr));
      p.add_u64("size", a->size);
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuMemMap: {
      const auto* a = static_cast<const cuMemMap_params*>(params);
      p.add_hex("ptr", static_cast<uint64_t>(a->ptr));
      p.add_u64("size", a->size);
      p.add_u64("offset", a->offset);
      char buf[32];
      std::snprintf(buf, sizeof(buf), "0x%016" PRIx64, static_cast<uint64_t>(a->handle));
      p.add("handle", json_string(buf));
      p.add_u64("flags", a->flags);
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuMemUnmap: {
      const auto* a = static_cast<const cuMemUnmap_params*>(params);
      p.add_hex("ptr", static_cast<uint64_t>(a->ptr));
      p.add_u64("size", a->size);
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuMemSetAccess: {
      const auto* a = static_cast<const cuMemSetAccess_params*>(params);
      p.add_hex("ptr", static_cast<uint64_t>(a->ptr));
      p.add_u64("size", a->size);
      p.add_u64("count", a->count);
      if (a->desc && a->count > 0) {
        p.add_u64("access_flags", static_cast<uint64_t>(a->desc[0].flags));
        p.add_u64("location_type", static_cast<uint64_t>(a->desc[0].location.type));
        p.add_i64("location_id", static_cast<int64_t>(a->desc[0].location.id));
      }
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuMemExportToShareableHandle: {
      const auto* a = static_cast<const cuMemExportToShareableHandle_params*>(params);
      char buf[32];
      std::snprintf(buf, sizeof(buf), "0x%016" PRIx64, static_cast<uint64_t>(a->handle));
      p.add("handle", json_string(buf));
      p.add_u64("handle_type", static_cast<uint64_t>(a->handleType));
      p.add_u64("flags", static_cast<uint64_t>(a->flags));
      if (succeeded && a->shareableHandle) {
        if (static_cast<uint64_t>(a->handleType) == 1) {
          int fd = 0;
          std::memcpy(&fd, a->shareableHandle, sizeof(fd));
          p.add_i64("shareable_fd", fd);
          p.add_str("shareable_handle_hex", hex_bytes(a->shareableHandle, 4));
#if CUDA_VERSION >= 12040
        } else if (a->handleType == CU_MEM_HANDLE_TYPE_FABRIC) {
          p.add_str("shareable_handle_hex", hex_bytes(a->shareableHandle, sizeof(CUmemFabricHandle)));
#endif
        }
      }
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuMemImportFromShareableHandle: {
      const auto* a = static_cast<const cuMemImportFromShareableHandle_params*>(params);
      p.add_u64("handle_type", static_cast<uint64_t>(a->shHandleType));
      // For POSIX file descriptors CUDA passes the fd value cast to void*; do
      // not dereference it. For other handle types record the pointer value.
      uint64_t raw = reinterpret_cast<uint64_t>(a->osHandle);
      if (static_cast<uint64_t>(a->shHandleType) == 1) {
        p.add_i64("os_handle_fd", static_cast<int64_t>(static_cast<int>(raw)));
      }
#if CUDA_VERSION >= 12040
      if (succeeded && a->shHandleType == CU_MEM_HANDLE_TYPE_FABRIC && a->osHandle) {
        p.add_str("fabric_handle_hex", hex_bytes(a->osHandle, sizeof(CUmemFabricHandle)));
      }
#endif
      p.add_hex("os_handle_raw", raw);
      if (is_exit && a->handle) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "0x%016" PRIx64, static_cast<uint64_t>(*a->handle));
        p.add("handle", json_string(buf));
      }
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuMemAlloc:
    case CUPTI_DRIVER_TRACE_CBID_cuMemAlloc_v2: {
      const auto* a = reinterpret_cast<const cuMemAlloc_v2_params*>(params);
      p.add_u64("size", a->bytesize);
      if (is_exit && a->dptr) p.add_hex("dptr", static_cast<uint64_t>(*a->dptr));
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuMemFree:
    case CUPTI_DRIVER_TRACE_CBID_cuMemFree_v2: {
      const auto* a = reinterpret_cast<const cuMemFree_v2_params*>(params);
      p.add_hex("dptr", static_cast<uint64_t>(a->dptr));
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuMemAllocFromPoolAsync:
    case CUPTI_DRIVER_TRACE_CBID_cuMemAllocFromPoolAsync_ptsz: {
      const auto* a = reinterpret_cast<const cuMemAllocFromPoolAsync_params*>(params);
      p.add_u64("size", a->bytesize);
      p.add_hex_ptr("pool", a->pool);
      p.add_hex_ptr("stream", a->hStream);
      if (is_exit && a->dptr) p.add_hex("dptr", static_cast<uint64_t>(*a->dptr));
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuMemPoolCreate: {
      const auto* a = static_cast<const cuMemPoolCreate_params*>(params);
      if (a->poolProps) {
        p.add_u64("location_type", static_cast<uint64_t>(a->poolProps->location.type));
        p.add_i64("location_id", static_cast<int64_t>(a->poolProps->location.id));
        p.add_u64("alloc_type", static_cast<uint64_t>(a->poolProps->allocType));
        p.add_u64("handle_types", static_cast<uint64_t>(a->poolProps->handleTypes));
      }
      if (is_exit && a->pool) p.add_hex_ptr("pool", *a->pool);
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuMemPoolDestroy: {
      const auto* a = static_cast<const cuMemPoolDestroy_params*>(params);
      p.add_hex_ptr("pool", a->pool);
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuMemPoolTrimTo: {
      const auto* a = static_cast<const cuMemPoolTrimTo_params*>(params);
      p.add_hex_ptr("pool", a->pool);
      p.add_u64("minBytesToKeep", a->minBytesToKeep);
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuMemPoolExportToShareableHandle: {
      const auto* a = static_cast<const cuMemPoolExportToShareableHandle_params*>(params);
      p.add_hex_ptr("pool", a->pool);
      p.add_u64("handle_type", static_cast<uint64_t>(a->handleType));
      p.add_u64("flags", static_cast<uint64_t>(a->flags));
      if (is_exit && a->handle_out) {
        p.add_str("shareable_handle_hex", hex_bytes(a->handle_out, 8));
      }
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuMemPoolImportFromShareableHandle: {
      const auto* a = static_cast<const cuMemPoolImportFromShareableHandle_params*>(params);
      p.add_u64("handle_type", static_cast<uint64_t>(a->handleType));
      p.add_hex_ptr("handle_raw", a->handle);
      if (is_exit && a->pool_out) p.add_hex_ptr("pool", *a->pool_out);
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuMemAllocAsync:
    case CUPTI_DRIVER_TRACE_CBID_cuMemAllocAsync_ptsz: {
      const auto* a = reinterpret_cast<const cuMemAllocAsync_params*>(params);
      p.add_u64("size", a->bytesize);
      p.add_hex_ptr("stream", a->hStream);
      if (is_exit && a->dptr) p.add_hex("dptr", static_cast<uint64_t>(*a->dptr));
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuMemFreeAsync:
    case CUPTI_DRIVER_TRACE_CBID_cuMemFreeAsync_ptsz: {
      const auto* a = reinterpret_cast<const cuMemFreeAsync_params*>(params);
      p.add_hex("dptr", static_cast<uint64_t>(a->dptr));
      p.add_hex_ptr("stream", a->hStream);
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuIpcGetMemHandle: {
      const auto* a = static_cast<const cuIpcGetMemHandle_params*>(params);
      p.add_hex("dptr", static_cast<uint64_t>(a->dptr));
      if (is_exit && a->pHandle) p.add_str("ipc_handle_hex", hex_bytes(a->pHandle, 64));
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuIpcOpenMemHandle:
    case CUPTI_DRIVER_TRACE_CBID_cuIpcOpenMemHandle_v2: {
      const auto* a = reinterpret_cast<const cuIpcOpenMemHandle_v2_params*>(params);
      p.add_u64("flags", a->Flags);
      p.add_str("ipc_handle_hex", hex_bytes(&a->handle, 64));
      if (is_exit && a->pdptr) p.add_hex("pdptr", static_cast<uint64_t>(*a->pdptr));
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuIpcCloseMemHandle: {
      const auto* a = static_cast<const cuIpcCloseMemHandle_params*>(params);
      p.add_hex("dptr", static_cast<uint64_t>(a->dptr));
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxRetain: {
      const auto* a = static_cast<const cuDevicePrimaryCtxRetain_params*>(params);
      p.add_i64("dev", static_cast<int64_t>(a->dev));
      if (is_exit && a->pctx) p.add_hex_ptr("ctx", *a->pctx);
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxRelease:
    case CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxRelease_v2: {
      const auto* a = reinterpret_cast<const cuDevicePrimaryCtxRelease_v2_params*>(params);
      p.add_i64("dev", static_cast<int64_t>(a->dev));
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuCtxCreate:
    case CUPTI_DRIVER_TRACE_CBID_cuCtxCreate_v2: {
      const auto* a = reinterpret_cast<const cuCtxCreate_v2_params*>(params);
      p.add_u64("flags", a->flags);
      p.add_i64("dev", static_cast<int64_t>(a->dev));
      if (is_exit && a->pctx) p.add_hex_ptr("ctx", *a->pctx);
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuCtxDestroy:
    case CUPTI_DRIVER_TRACE_CBID_cuCtxDestroy_v2: {
      const auto* a = reinterpret_cast<const cuCtxDestroy_v2_params*>(params);
      p.add_hex_ptr("ctx", a->ctx);
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuStreamCreate: {
      const auto* a = static_cast<const cuStreamCreate_params*>(params);
      p.add_u64("flags", a->Flags);
      if (is_exit && a->phStream) p.add_hex_ptr("stream", *a->phStream);
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuStreamDestroy:
    case CUPTI_DRIVER_TRACE_CBID_cuStreamDestroy_v2: {
      const auto* a = reinterpret_cast<const cuStreamDestroy_v2_params*>(params);
      p.add_hex_ptr("stream", a->hStream);
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuEventCreate: {
      const auto* a = static_cast<const cuEventCreate_params*>(params);
      p.add_u64("flags", a->Flags);
      if (is_exit && a->phEvent) p.add_hex_ptr("event", *a->phEvent);
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuEventDestroy:
    case CUPTI_DRIVER_TRACE_CBID_cuEventDestroy_v2: {
      const auto* a = reinterpret_cast<const cuEventDestroy_v2_params*>(params);
      p.add_hex_ptr("event", a->hEvent);
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuModuleLoad:
    case CUPTI_DRIVER_TRACE_CBID_cuModuleLoadData:
    case CUPTI_DRIVER_TRACE_CBID_cuModuleLoadDataEx:
    case CUPTI_DRIVER_TRACE_CBID_cuModuleLoadFatBinary: {
      if (cbid == CUPTI_DRIVER_TRACE_CBID_cuModuleLoadData) {
        const auto* a = static_cast<const cuModuleLoadData_params*>(params);
        if (is_exit && a->module) p.add_hex_ptr("module", *a->module);
      } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuModuleLoadDataEx) {
        const auto* a = static_cast<const cuModuleLoadDataEx_params*>(params);
        if (is_exit && a->module) p.add_hex_ptr("module", *a->module);
      } else if (cbid == CUPTI_DRIVER_TRACE_CBID_cuModuleLoad) {
        const auto* a = static_cast<const cuModuleLoad_params*>(params);
        p.add_str("filename", a->fname ? a->fname : "");
        if (is_exit && a->module) p.add_hex_ptr("module", *a->module);
      }
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuModuleUnload: {
      const auto* a = static_cast<const cuModuleUnload_params*>(params);
      p.add_hex_ptr("module", a->hmod);
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuGraphCreate: {
      const auto* a = static_cast<const cuGraphCreate_params*>(params);
      p.add_u64("flags", a->flags);
      if (is_exit && a->phGraph) p.add_hex_ptr("graph", *a->phGraph);
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuGraphDestroy: {
      const auto* a = static_cast<const cuGraphDestroy_params*>(params);
      p.add_hex_ptr("graph", a->hGraph);
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate:
    case CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate_v2: {
      const auto* a = reinterpret_cast<const cuGraphInstantiate_v2_params*>(params);
      p.add_hex_ptr("graph", a->hGraph);
      if (is_exit && a->phGraphExec) p.add_hex_ptr("graph_exec", *a->phGraphExec);
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags: {
      const auto* a = static_cast<const cuGraphInstantiateWithFlags_params*>(params);
      p.add_hex_ptr("graph", a->hGraph);
      p.add_u64("flags", a->flags);
      if (is_exit && a->phGraphExec) p.add_hex_ptr("graph_exec", *a->phGraphExec);
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuGraphExecDestroy: {
      const auto* a = static_cast<const cuGraphExecDestroy_params*>(params);
      p.add_hex_ptr("graph_exec", a->hGraphExec);
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuGraphUpload:
    case CUPTI_DRIVER_TRACE_CBID_cuGraphUpload_ptsz: {
      const auto* a = reinterpret_cast<const cuGraphUpload_params*>(params);
      p.add_hex_ptr("graph_exec", a->hGraph);
      p.add_hex_ptr("stream", a->hStream);
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch:
    case CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz: {
      const auto* a = reinterpret_cast<const cuGraphLaunch_params*>(params);
      p.add_hex_ptr("graph_exec", a->hGraph);
      p.add_hex_ptr("stream", a->hStream);
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture:
    case CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_v2: {
      const auto* a = static_cast<const cuStreamBeginCapture_v2_params*>(params);
      p.add_hex_ptr("stream", a->hStream);
      p.add_u64("mode", static_cast<uint64_t>(a->mode));
      break;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuStreamEndCapture: {
      const auto* a = static_cast<const cuStreamEndCapture_params*>(params);
      p.add_hex_ptr("stream", a->hStream);
      if (is_exit && a->phGraph) p.add_hex_ptr("graph", *a->phGraph);
      break;
    }
    default:
      break;
  }
}

void parse_runtime_params(CUpti_CallbackId cbid, const void* params, bool is_exit,
                          ParamsParts& p) {
  if (!params) return;
  switch (cbid) {
    case CUPTI_RUNTIME_TRACE_CBID_cudaMalloc_v3020: {
      const auto* a = static_cast<const cudaMalloc_v3020_params*>(params);
      p.add_u64("size", a->size);
      if (is_exit && a->devPtr) p.add_hex_ptr("devPtr", *a->devPtr);
      break;
    }
    case CUPTI_RUNTIME_TRACE_CBID_cudaFree_v3020: {
      const auto* a = static_cast<const cudaFree_v3020_params*>(params);
      p.add_hex_ptr("devPtr", a->devPtr);
      break;
    }
    case CUPTI_RUNTIME_TRACE_CBID_cudaMallocAsync_v11020:
    case CUPTI_RUNTIME_TRACE_CBID_cudaMallocAsync_ptsz_v11020: {
      const auto* a = reinterpret_cast<const cudaMallocAsync_v11020_params*>(params);
      p.add_u64("size", a->size);
      p.add_hex_ptr("stream", a->hStream);
      if (is_exit && a->devPtr) p.add_hex_ptr("devPtr", *a->devPtr);
      break;
    }
    case CUPTI_RUNTIME_TRACE_CBID_cudaFreeAsync_v11020:
    case CUPTI_RUNTIME_TRACE_CBID_cudaFreeAsync_ptsz_v11020: {
      const auto* a = reinterpret_cast<const cudaFreeAsync_v11020_params*>(params);
      p.add_hex_ptr("devPtr", a->devPtr);
      p.add_hex_ptr("stream", a->hStream);
      break;
    }
    case CUPTI_RUNTIME_TRACE_CBID_cudaIpcGetMemHandle_v4010: {
      const auto* a = static_cast<const cudaIpcGetMemHandle_v4010_params*>(params);
      p.add_hex_ptr("devPtr", a->devPtr);
      if (is_exit && a->handle) p.add_str("ipc_handle_hex", hex_bytes(a->handle, 64));
      break;
    }
    case CUPTI_RUNTIME_TRACE_CBID_cudaIpcOpenMemHandle_v4010: {
      const auto* a = static_cast<const cudaIpcOpenMemHandle_v4010_params*>(params);
      p.add_u64("flags", a->flags);
      p.add_str("ipc_handle_hex", hex_bytes(&a->handle, 64));
      if (is_exit && a->devPtr) p.add_hex_ptr("devPtr", *a->devPtr);
      break;
    }
    case CUPTI_RUNTIME_TRACE_CBID_cudaIpcCloseMemHandle_v4010: {
      const auto* a = static_cast<const cudaIpcCloseMemHandle_v4010_params*>(params);
      p.add_hex_ptr("devPtr", a->devPtr);
      break;
    }
    case CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolCreate_v11020: {
      const auto* a = static_cast<const cudaMemPoolCreate_v11020_params*>(params);
      if (a->poolProps) {
        p.add_u64("location_type", static_cast<uint64_t>(a->poolProps->location.type));
        p.add_i64("location_id", static_cast<int64_t>(a->poolProps->location.id));
        p.add_u64("alloc_type", static_cast<uint64_t>(a->poolProps->allocType));
        p.add_u64("handle_types", static_cast<uint64_t>(a->poolProps->handleTypes));
      }
      if (is_exit && a->memPool) p.add_hex_ptr("memPool", *a->memPool);
      break;
    }
    case CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolDestroy_v11020: {
      const auto* a = static_cast<const cudaMemPoolDestroy_v11020_params*>(params);
      p.add_hex_ptr("memPool", a->memPool);
      break;
    }
    case CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolTrimTo_v11020: {
      const auto* a = static_cast<const cudaMemPoolTrimTo_v11020_params*>(params);
      p.add_hex_ptr("memPool", a->memPool);
      p.add_u64("minBytesToKeep", a->minBytesToKeep);
      break;
    }
    case CUPTI_RUNTIME_TRACE_CBID_cudaStreamCreate_v3020: {
      const auto* a = static_cast<const cudaStreamCreate_v3020_params*>(params);
      if (is_exit && a->pStream) p.add_hex_ptr("stream", *a->pStream);
      break;
    }
    case CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiate_v10000:
    case CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiate_v12000: {
      const auto* a = reinterpret_cast<const cudaGraphInstantiate_v12000_params*>(params);
      p.add_hex_ptr("graph", a->graph);
      p.add_u64("flags", a->flags);
      if (is_exit && a->pGraphExec) p.add_hex_ptr("graph_exec", *a->pGraphExec);
      break;
    }
    case CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiateWithFlags_v11040: {
      const auto* a = static_cast<const cudaGraphInstantiateWithFlags_v11040_params*>(params);
      p.add_hex_ptr("graph", a->graph);
      p.add_u64("flags", a->flags);
      if (is_exit && a->pGraphExec) p.add_hex_ptr("graph_exec", *a->pGraphExec);
      break;
    }
    case CUPTI_RUNTIME_TRACE_CBID_cudaGraphUpload_v10000:
    case CUPTI_RUNTIME_TRACE_CBID_cudaGraphUpload_ptsz_v10000: {
      const auto* a = reinterpret_cast<const cudaGraphUpload_v10000_params*>(params);
      p.add_hex_ptr("graph_exec", a->graphExec);
      p.add_hex_ptr("stream", a->stream);
      break;
    }
    case CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000:
    case CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000: {
      const auto* a = reinterpret_cast<const cudaGraphLaunch_v10000_params*>(params);
      p.add_hex_ptr("graph_exec", a->graphExec);
      p.add_hex_ptr("stream", a->stream);
      break;
    }
    case CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecDestroy_v10000: {
      const auto* a = static_cast<const cudaGraphExecDestroy_v10000_params*>(params);
      p.add_hex_ptr("graph_exec", a->graphExec);
      break;
    }
    case CUPTI_RUNTIME_TRACE_CBID_cudaGraphDestroy_v10000: {
      const auto* a = static_cast<const cudaGraphDestroy_v10000_params*>(params);
      p.add_hex_ptr("graph", a->graph);
      break;
    }
    case CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCapture_v10000:
    case CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCapture_ptsz_v10000: {
      const auto* a = reinterpret_cast<const cudaStreamBeginCapture_v10000_params*>(params);
      p.add_hex_ptr("stream", a->stream);
      p.add_u64("mode", static_cast<uint64_t>(a->mode));
      break;
    }
    default:
      break;
  }
}

// ---------------------------------------------------------------------------
// Selected callback IDs
// ---------------------------------------------------------------------------
const std::vector<uint32_t>& driver_cbids() {
  static const std::vector<uint32_t>* vp = new std::vector<uint32_t>{
      CUPTI_DRIVER_TRACE_CBID_cuCtxCreate,
      CUPTI_DRIVER_TRACE_CBID_cuCtxCreate_v2,
      CUPTI_DRIVER_TRACE_CBID_cuCtxCreate_v3,
      CUPTI_DRIVER_TRACE_CBID_cuCtxDestroy,
      CUPTI_DRIVER_TRACE_CBID_cuCtxDestroy_v2,
      CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxRetain,
      CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxRelease,
      CUPTI_DRIVER_TRACE_CBID_cuDevicePrimaryCtxRelease_v2,
      CUPTI_DRIVER_TRACE_CBID_cuStreamCreate,
      CUPTI_DRIVER_TRACE_CBID_cuStreamDestroy,
      CUPTI_DRIVER_TRACE_CBID_cuStreamDestroy_v2,
      CUPTI_DRIVER_TRACE_CBID_cuEventCreate,
      CUPTI_DRIVER_TRACE_CBID_cuEventDestroy,
      CUPTI_DRIVER_TRACE_CBID_cuEventDestroy_v2,
      CUPTI_DRIVER_TRACE_CBID_cuModuleLoad,
      CUPTI_DRIVER_TRACE_CBID_cuModuleLoadData,
      CUPTI_DRIVER_TRACE_CBID_cuModuleLoadDataEx,
      CUPTI_DRIVER_TRACE_CBID_cuModuleLoadFatBinary,
      CUPTI_DRIVER_TRACE_CBID_cuModuleUnload,
      CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadData,
      CUPTI_DRIVER_TRACE_CBID_cuLibraryLoadFromFile,
      CUPTI_DRIVER_TRACE_CBID_cuLibraryUnload,
      CUPTI_DRIVER_TRACE_CBID_cuMemAlloc,
      CUPTI_DRIVER_TRACE_CBID_cuMemAlloc_v2,
      CUPTI_DRIVER_TRACE_CBID_cuMemFree,
      CUPTI_DRIVER_TRACE_CBID_cuMemFree_v2,
      CUPTI_DRIVER_TRACE_CBID_cuMemAllocAsync,
      CUPTI_DRIVER_TRACE_CBID_cuMemAllocAsync_ptsz,
      CUPTI_DRIVER_TRACE_CBID_cuMemFreeAsync,
      CUPTI_DRIVER_TRACE_CBID_cuMemFreeAsync_ptsz,
      CUPTI_DRIVER_TRACE_CBID_cuMemAllocFromPoolAsync,
      CUPTI_DRIVER_TRACE_CBID_cuMemAllocFromPoolAsync_ptsz,
      CUPTI_DRIVER_TRACE_CBID_cuMemPoolCreate,
      CUPTI_DRIVER_TRACE_CBID_cuMemPoolDestroy,
      CUPTI_DRIVER_TRACE_CBID_cuMemPoolTrimTo,
      CUPTI_DRIVER_TRACE_CBID_cuMemPoolExportToShareableHandle,
      CUPTI_DRIVER_TRACE_CBID_cuMemPoolImportFromShareableHandle,
      CUPTI_DRIVER_TRACE_CBID_cuMemAddressReserve,
      CUPTI_DRIVER_TRACE_CBID_cuMemAddressFree,
      CUPTI_DRIVER_TRACE_CBID_cuMemCreate,
      CUPTI_DRIVER_TRACE_CBID_cuMemRelease,
      CUPTI_DRIVER_TRACE_CBID_cuMemMap,
      CUPTI_DRIVER_TRACE_CBID_cuMemUnmap,
      CUPTI_DRIVER_TRACE_CBID_cuMemSetAccess,
      CUPTI_DRIVER_TRACE_CBID_cuMemExportToShareableHandle,
      CUPTI_DRIVER_TRACE_CBID_cuMemImportFromShareableHandle,
      CUPTI_DRIVER_TRACE_CBID_cuIpcGetMemHandle,
      CUPTI_DRIVER_TRACE_CBID_cuIpcOpenMemHandle,
      CUPTI_DRIVER_TRACE_CBID_cuIpcOpenMemHandle_v2,
      CUPTI_DRIVER_TRACE_CBID_cuIpcCloseMemHandle,
      CUPTI_DRIVER_TRACE_CBID_cuGraphCreate,
      CUPTI_DRIVER_TRACE_CBID_cuGraphDestroy,
      CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate,
      CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiate_v2,
      CUPTI_DRIVER_TRACE_CBID_cuGraphInstantiateWithFlags,
      CUPTI_DRIVER_TRACE_CBID_cuGraphExecDestroy,
      CUPTI_DRIVER_TRACE_CBID_cuGraphUpload,
      CUPTI_DRIVER_TRACE_CBID_cuGraphUpload_ptsz,
      CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch,
      CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz,
      CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture,
      CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_v2,
      CUPTI_DRIVER_TRACE_CBID_cuStreamEndCapture,
  };
  return *vp;
}

const std::vector<uint32_t>& runtime_cbids() {
  static const std::vector<uint32_t>* vp = new std::vector<uint32_t>{
      CUPTI_RUNTIME_TRACE_CBID_cudaMalloc_v3020,
      CUPTI_RUNTIME_TRACE_CBID_cudaFree_v3020,
      CUPTI_RUNTIME_TRACE_CBID_cudaMallocAsync_v11020,
      CUPTI_RUNTIME_TRACE_CBID_cudaMallocAsync_ptsz_v11020,
      CUPTI_RUNTIME_TRACE_CBID_cudaFreeAsync_v11020,
      CUPTI_RUNTIME_TRACE_CBID_cudaFreeAsync_ptsz_v11020,
      CUPTI_RUNTIME_TRACE_CBID_cudaIpcGetMemHandle_v4010,
      CUPTI_RUNTIME_TRACE_CBID_cudaIpcOpenMemHandle_v4010,
      CUPTI_RUNTIME_TRACE_CBID_cudaIpcCloseMemHandle_v4010,
      CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolCreate_v11020,
      CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolDestroy_v11020,
      CUPTI_RUNTIME_TRACE_CBID_cudaMemPoolTrimTo_v11020,
      CUPTI_RUNTIME_TRACE_CBID_cudaStreamCreate_v3020,
      CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiate_v10000,
      CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiate_v12000,
      CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiateWithFlags_v11040,
      CUPTI_RUNTIME_TRACE_CBID_cudaGraphUpload_v10000,
      CUPTI_RUNTIME_TRACE_CBID_cudaGraphUpload_ptsz_v10000,
      CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000,
      CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000,
      CUPTI_RUNTIME_TRACE_CBID_cudaGraphExecDestroy_v10000,
      CUPTI_RUNTIME_TRACE_CBID_cudaGraphDestroy_v10000,
      CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCapture_v10000,
      CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCapture_ptsz_v10000,
  };
  return *vp;
}

bool is_interesting_driver_cbid(uint32_t cbid) {
  static const std::unordered_set<uint32_t>* sp =
      new std::unordered_set<uint32_t>(driver_cbids().begin(), driver_cbids().end());
  return sp->count(cbid) != 0;
}
bool is_interesting_runtime_cbid(uint32_t cbid) {
  static const std::unordered_set<uint32_t>* sp =
      new std::unordered_set<uint32_t>(runtime_cbids().begin(), runtime_cbids().end());
  return sp->count(cbid) != 0;
}

// ---------------------------------------------------------------------------
// Calibration and scope marker
// ---------------------------------------------------------------------------
int64_t estimate_epoch_offset_locked(CollectorState* st) {
  uint64_t tsp = 0;
  CUptiResult r = cuptiGetTimestamp(&tsp);
  uint64_t wall = now_wall_ns();
  if (r == CUPTI_SUCCESS) {
    st->calibration_offset_ns = static_cast<int64_t>(wall) - static_cast<int64_t>(tsp);
    st->calibration_ok = true;
    return st->calibration_offset_ns;
  }
  st->calibration_ok = false;
  return 0;
}

std::string scope_line(const std::string& scope, uint64_t wall_ns, uint64_t mono_ns,
                       uint64_t cupti_ts, bool cupti_ok, int64_t epoch_offset) {
  int rank = lookup_rank(static_cast<int>(getpid()));
  std::ostringstream os;
  os << "{\"kind\":\"scope\",\"scope\":" << json_string(scope)
     << ",\"pid\":" << getpid() << ",\"tid\":" << gettid_fast()
     << ",\"tp_rank\":" << rank
     << ",\"wall_ns\":" << wall_ns << ",\"mono_ns\":" << mono_ns
     << ",\"cupti_ts\":" << cupti_ts << ",\"cupti_ts_ok\":" << (cupti_ok ? "true" : "false")
     << ",\"epoch_offset_ns\":" << epoch_offset
     << ",\"scope_inherited\":true}";
  return os.str();
}

// ---------------------------------------------------------------------------
// Activity buffer callbacks
// ---------------------------------------------------------------------------
void CUPTIAPI buffer_requested(uint8_t** buffer, size_t* size,
                               size_t* max_num_records) {
  *max_num_records = 0;
  CollectorState* st = g_state;
  uint8_t* ptr = nullptr;
  size_t sz = kActivityBufferSize;
  if (st) {
    std::lock_guard<std::mutex> lk(st->pool_mtx);
    if (!st->free_buffers.empty()) {
      BufferSlot slot = st->free_buffers.back();
      st->free_buffers.pop_back();
      ptr = slot.ptr;
      sz = slot.size;
    }
    st->buffers_requested.fetch_add(1, std::memory_order_relaxed);
  }
  if (!ptr) {
    ptr = static_cast<uint8_t*>(std::malloc(sz));
    if (st) {
      st->buffers_allocated.fetch_add(1, std::memory_order_relaxed);
    }
  }
  *buffer = ptr;
  *size = sz;
}

std::string memory2_line(const CUpti_ActivityMemory4* rec) {
  CollectorState* st = g_state;
  uint32_t op = static_cast<uint32_t>(rec->memoryOperationType);
  const char* opstr = (op == CUPTI_ACTIVITY_MEMORY_OPERATION_TYPE_ALLOCATION)
                          ? "allocation"
                          : (op == CUPTI_ACTIVITY_MEMORY_OPERATION_TYPE_RELEASE ? "release"
                                                                               : "unknown");
  ApiMeta meta;
  bool has_meta = false;
  if (st) {
    std::lock_guard<std::mutex> lk(st->meta_mtx);
    auto try_domain = [&](uint32_t domain) -> bool {
      uint64_t key = (static_cast<uint64_t>(domain) << 32) | rec->correlationId;
      auto it = st->api_meta.find(key);
      if (it != st->api_meta.end()) {
        meta = it->second;
        return true;
      }
      return false;
    };
    // Runtime allocation is the common path; fall back to driver.
    if (!try_domain(CUPTI_CB_DOMAIN_RUNTIME_API)) try_domain(CUPTI_CB_DOMAIN_DRIVER_API);
    has_meta = !meta.api.empty() || !meta.stack_json.empty() || meta.has_result;
  }
  int rank = lookup_rank(static_cast<int>(rec->processId));
  int64_t offset = st ? st->calibration_offset_ns : 0;
  bool calib_ok = st ? st->calibration_ok : false;
  uint64_t epoch_est = 0;
  if (calib_ok && rec->timestamp > 0) {
    int64_t est = static_cast<int64_t>(rec->timestamp) + offset;
    epoch_est = est > 0 ? static_cast<uint64_t>(est) : 0;
  }
  std::ostringstream os;
  os << "{\"kind\":\"activity\",\"activity\":\"memory2\""
     << ",\"operation\":" << json_string(opstr)
     << ",\"memory_kind\":" << static_cast<uint32_t>(rec->memoryKind)
     << ",\"correlation_id\":" << rec->correlationId
     << ",\"address\":" << json_string(hex_u64(rec->address))
     << ",\"address_u64\":" << rec->address
     << ",\"bytes\":" << rec->bytes
     << ",\"timestamp_ns\":" << rec->timestamp
     << ",\"epoch_est_ns\":" << epoch_est
     << ",\"calibrated\":" << (calib_ok ? "true" : "false")
     << ",\"pc\":" << json_string(hex_u64(rec->PC))
     << ",\"pid\":" << rec->processId
     << ",\"tp_rank\":" << rank
     << ",\"device_id\":" << rec->deviceId
     << ",\"context_id\":" << rec->contextId
     << ",\"stream_id\":" << rec->streamId
     << ",\"is_async\":" << (rec->isAsync ? "true" : "false")
     << ",\"name\":" << json_string(rec->name ? rec->name : "")
     << ",\"source\":" << json_string(rec->source ? rec->source : "")
     << ",\"pool_type\":" << json_string(pool_type_name(rec->memoryPoolConfig.memoryPoolType))
     << ",\"pool_address\":" << json_string(hex_u64(rec->memoryPoolConfig.address))
     << ",\"pool_release_threshold\":" << rec->memoryPoolConfig.releaseThreshold
     << ",\"pool_size_or_pid\":" << rec->memoryPoolConfig.pool.size
     << ",\"pool_utilized_size\":" << rec->memoryPoolConfig.utilizedSize
     << ",\"tid\":" << (has_meta && meta.tid ? meta.tid : 0)
     << ",\"allocation_api\":" << (has_meta && !meta.api.empty() ? json_string(meta.api) : "null")
     << ",\"native_call_stack\":" << (has_meta && !meta.stack_json.empty() ? meta.stack_json : "[]")
     << ",\"semantic_scope\":"
     << json_string(has_meta && !meta.scope.empty() ? meta.scope : current_scope())
     << ",\"allocation_result\":"
     << (has_meta && meta.has_result ? std::to_string(meta.result) : "null")
     << "}";
  return os.str();
}

std::string memory_pool_line(const PoolActivity* rec) {
  int rank = lookup_rank(static_cast<int>(rec->processId));
  CollectorState* st = g_state;
  int64_t offset = st ? st->calibration_offset_ns : 0;
  uint64_t epoch_est = 0;
  if (st && st->calibration_ok && rec->timestamp > 0) {
    int64_t est = static_cast<int64_t>(rec->timestamp) + offset;
    epoch_est = est > 0 ? static_cast<uint64_t>(est) : 0;
  }
  std::ostringstream os;
  os << "{\"kind\":\"activity\",\"activity\":\"memory_pool\""
     << ",\"operation\":" << json_string(pool_op_name(rec->memoryPoolOperationType))
     << ",\"pool_type\":" << json_string(pool_type_name(rec->memoryPoolType))
     << ",\"correlation_id\":" << rec->correlationId
     << ",\"pid\":" << rec->processId
     << ",\"tp_rank\":" << rank
     << ",\"device_id\":" << rec->deviceId
     << ",\"address\":" << json_string(hex_u64(rec->address))
     << ",\"size\":" << rec->size
     << ",\"release_threshold\":" << rec->releaseThreshold
     << ",\"utilized_size\":" << rec->utilizedSize
     << ",\"min_bytes_to_keep\":" << static_cast<uint64_t>(rec->minBytesToKeep)
#if CUDA_VERSION >= 13000
     << ",\"is_managed\":" << (rec->isManagedPool ? "true" : "false")
#endif
     << ",\"timestamp_ns\":" << rec->timestamp
     << ",\"epoch_est_ns\":" << epoch_est << "}";
  return os.str();
}

std::string api_activity_line(const CUpti_ActivityAPI* rec, bool driver) {
  CollectorState* st = g_state;
  CUpti_CallbackDomain domain =
      driver ? CUPTI_CB_DOMAIN_DRIVER_API : CUPTI_CB_DOMAIN_RUNTIME_API;
  std::string name = api_name_for(domain, rec->cbid);
  int rank = lookup_rank(static_cast<int>(rec->processId));
  int64_t offset = st ? st->calibration_offset_ns : 0;
  uint64_t epoch_est = 0;
  if (st && st->calibration_ok && rec->start > 0) {
    int64_t est = static_cast<int64_t>(rec->start) + offset;
    epoch_est = est > 0 ? static_cast<uint64_t>(est) : 0;
  }
  std::ostringstream os;
  os << "{\"kind\":\"activity\",\"activity\":\"api_activity\""
     << ",\"domain\":" << json_string(driver ? "driver" : "runtime")
     << ",\"cbid\":" << rec->cbid << ",\"api\":" << json_string(name)
     << ",\"start_ns\":" << rec->start << ",\"end_ns\":" << rec->end
     << ",\"epoch_est_ns\":" << epoch_est
     << ",\"pid\":" << rec->processId << ",\"tp_rank\":" << rank
     << ",\"tid\":" << rec->threadId
     << ",\"correlation_id\":" << rec->correlationId
     << ",\"return_value\":" << rec->returnValue << "}";
  return os.str();
}

std::string context_activity_line(const CUpti_ActivityContext3* rec) {
  int rank = lookup_rank(static_cast<int>(getpid()));
  std::ostringstream os;
  os << "{\"kind\":\"activity\",\"activity\":\"context\""
     << ",\"context_id\":" << rec->contextId
     << ",\"device_id\":" << rec->deviceId
     << ",\"compute_api_kind\":" << rec->computeApiKind
     << ",\"null_stream_id\":" << rec->nullStreamId
     << ",\"parent_context_id\":" << rec->parentContextId
     << ",\"is_green_context\":" << (rec->isGreenContext ? "true" : "false")
     << ",\"num_multiprocessors\":" << rec->numMultiprocessors
     << ",\"pid\":" << getpid() << ",\"tp_rank\":" << rank << "}";
  return os.str();
}

std::string external_corr_line(const CUpti_ActivityExternalCorrelation* rec) {
  std::ostringstream os;
  os << "{\"kind\":\"activity\",\"activity\":\"external_correlation\""
     << ",\"external_kind\":" << rec->externalKind
     << ",\"external_id\":" << rec->externalId
     << ",\"correlation_id\":" << rec->correlationId
     << ",\"pid\":" << getpid() << "}";
  return os.str();
}

void CUPTIAPI buffer_completed(CUcontext /*context*/, uint32_t /*stream_id*/,
                               uint8_t* buffer, size_t /*size*/, size_t valid_size) {
  CollectorState* st = g_state;
  if (!st) return;
  size_t rec_size = 0;
  CUpti_Activity* record = nullptr;
  while (true) {
    CUptiResult status =
        cuptiActivityGetNextRecord(buffer, valid_size, &record);
    if (status == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
    if (status != CUPTI_SUCCESS) break;
    if (!record) break;
    st->activity_records.fetch_add(1, std::memory_order_relaxed);
    switch (record->kind) {
      case CUPTI_ACTIVITY_KIND_MEMORY2: {
        st->memory_records.fetch_add(1, std::memory_order_relaxed);
        auto* rec = reinterpret_cast<CUpti_ActivityMemory4*>(record);
        emit_line(memory2_line(rec));
        break;
      }
      case CUPTI_ACTIVITY_KIND_MEMORY_POOL: {
        st->pool_records.fetch_add(1, std::memory_order_relaxed);
        auto* rec = reinterpret_cast<PoolActivity*>(record);
        emit_line(memory_pool_line(rec));
        break;
      }
      case CUPTI_ACTIVITY_KIND_DRIVER: {
        st->api_records_total.fetch_add(1, std::memory_order_relaxed);
        auto* rec = reinterpret_cast<CUpti_ActivityAPI*>(record);
        {
          std::lock_guard<std::mutex> lk(st->counts_mtx);
          st->driver_cbid_counts[rec->cbid]++;
        }
        if (st->api_trace && is_interesting_driver_cbid(rec->cbid)) {
          st->api_records_written.fetch_add(1, std::memory_order_relaxed);
          emit_line(api_activity_line(rec, true));
        }
        break;
      }
      case CUPTI_ACTIVITY_KIND_RUNTIME: {
        st->api_records_total.fetch_add(1, std::memory_order_relaxed);
        auto* rec = reinterpret_cast<CUpti_ActivityAPI*>(record);
        {
          std::lock_guard<std::mutex> lk(st->counts_mtx);
          st->runtime_cbid_counts[rec->cbid]++;
        }
        if (st->api_trace && is_interesting_runtime_cbid(rec->cbid)) {
          st->api_records_written.fetch_add(1, std::memory_order_relaxed);
          emit_line(api_activity_line(rec, false));
        }
        break;
      }
      case CUPTI_ACTIVITY_KIND_CONTEXT: {
        st->context_records.fetch_add(1, std::memory_order_relaxed);
        auto* rec = reinterpret_cast<CUpti_ActivityContext3*>(record);
        emit_line(context_activity_line(rec));
        break;
      }
      case CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION: {
        st->external_records.fetch_add(1, std::memory_order_relaxed);
        auto* rec = reinterpret_cast<CUpti_ActivityExternalCorrelation*>(record);
        emit_line(external_corr_line(rec));
        break;
      }
      default:
        st->other_records.fetch_add(1, std::memory_order_relaxed);
        break;
    }
    (void)rec_size;
  }
  st->buffers_completed.fetch_add(1, std::memory_order_relaxed);
  st->flush_count.fetch_add(1, std::memory_order_relaxed);
  {
    std::lock_guard<std::mutex> lk(st->pool_mtx);
    if (st->free_buffers.size() < kMaxPreallocatedBuffers) {
      st->free_buffers.push_back({buffer, kActivityBufferSize});
    } else {
      std::free(buffer);
    }
  }
}

// ---------------------------------------------------------------------------
// Driver/runtime callback
// ---------------------------------------------------------------------------
std::string api_callback_line(CUpti_CallbackDomain domain, CUpti_CallbackId cbid,
                              const CUpti_CallbackData* cb, bool exit_site,
                              const ApiMeta& meta, const std::string& params_json,
                              int rank) {
  const char* site = exit_site ? "exit" : "enter";
  uint32_t result = 0;
  bool has_result = false;
  if (exit_site && cb->functionReturnValue) {
    result = *reinterpret_cast<const uint32_t*>(cb->functionReturnValue);
    has_result = true;
  }
  std::ostringstream os;
  os << "{\"kind\":\"api_callback\",\"site\":" << json_string(site)
     << ",\"domain\":" << json_string(domain == CUPTI_CB_DOMAIN_DRIVER_API ? "driver" : "runtime")
     << ",\"cbid\":" << static_cast<uint32_t>(cbid)
     << ",\"api\":" << json_string(cb->functionName ? cb->functionName : meta.api)
     << ",\"correlation_id\":" << cb->correlationId
     << ",\"pid\":" << getpid() << ",\"tid\":" << gettid_fast()
     << ",\"tp_rank\":" << rank
     << ",\"wall_ns\":" << meta.wall_ns << ",\"mono_ns\":" << meta.mono_ns
     << ",\"context_uid\":" << cb->contextUid
     << ",\"context_ptr\":" << json_string(hex_u64(reinterpret_cast<uint64_t>(cb->context)))
     << ",\"result\":" << (has_result ? std::to_string(result) : "null")
     << ",\"native_call_stack\":" << (meta.stack_json.empty() ? "[]" : meta.stack_json)
     << ",\"semantic_scope\":" << json_string(meta.scope)
     << ",\"params\":" << params_json << "}";
  return os.str();
}

void CUPTIAPI api_callback(void* /*userdata*/, CUpti_CallbackDomain domain,
                           CUpti_CallbackId cbid, const void* cbdata) {
  CollectorState* st = g_state;
  if (!st || !st->started.load(std::memory_order_relaxed) ||
      st->stopping.load(std::memory_order_relaxed)) {
    return;
  }
  if (domain != CUPTI_CB_DOMAIN_DRIVER_API &&
      domain != CUPTI_CB_DOMAIN_RUNTIME_API) {
    return;
  }
  const CUpti_CallbackData* cb = static_cast<const CUpti_CallbackData*>(cbdata);
  if (!cb) return;
  const bool is_exit = (cb->callbackSite == CUPTI_API_EXIT);
  const bool driver = (domain == CUPTI_CB_DOMAIN_DRIVER_API);
  const uint64_t key = (static_cast<uint64_t>(domain) << 32) | cb->correlationId;
  ApiMeta meta;
  if (!is_exit) {
    meta.api = cb->functionName ? cb->functionName : "";
    std::string stack_symbols;
    meta.stack_json = stack_frames_json(&stack_symbols);
    meta.scope = current_scope();
    meta.tid = gettid_fast();
    meta.domain = static_cast<uint32_t>(domain);
    meta.wall_ns = static_cast<int64_t>(now_wall_ns());
    meta.mono_ns = static_cast<int64_t>(now_mono_ns());
    {
      std::lock_guard<std::mutex> lk(st->meta_mtx);
      st->api_meta[key] = meta;
    }
  } else {
    std::lock_guard<std::mutex> lk(st->meta_mtx);
    auto it = st->api_meta.find(key);
    if (it != st->api_meta.end()) {
      meta = it->second;
      if (cb->functionReturnValue) {
        it->second.result = *reinterpret_cast<const uint32_t*>(cb->functionReturnValue);
        it->second.has_result = true;
      }
    } else {
      meta.api = cb->functionName ? cb->functionName : "";
      meta.scope = current_scope();
      meta.tid = gettid_fast();
      meta.wall_ns = static_cast<int64_t>(now_wall_ns());
      meta.mono_ns = static_cast<int64_t>(now_mono_ns());
    }
  }
  ParamsParts parts;
  if (driver) {
    const bool succeeded = is_exit && cb->functionReturnValue &&
        *static_cast<const CUresult*>(cb->functionReturnValue) == CUDA_SUCCESS;
    parse_driver_params(cbid, cb->functionParams, is_exit, parts, succeeded);
  } else {
    parse_runtime_params(cbid, cb->functionParams, is_exit, parts);
  }
  int rank = lookup_rank(static_cast<int>(getpid()));
  emit_line(api_callback_line(domain, cbid, cb, is_exit, meta, parts.json(), rank));
  st->callback_api_events.fetch_add(1, std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Resource callback
// ---------------------------------------------------------------------------
void CUPTIAPI resource_callback(void* /*userdata*/, CUpti_CallbackDomain domain,
                                CUpti_CallbackId cbid, const void* cbdata) {
  CollectorState* st = g_state;
  if (!st || !st->started.load(std::memory_order_relaxed) ||
      st->stopping.load(std::memory_order_relaxed)) {
    return;
  }
  if (domain != CUPTI_CB_DOMAIN_RESOURCE || !cbdata) return;
  const CUpti_ResourceData* rd = static_cast<const CUpti_ResourceData*>(cbdata);
  std::string event_name = "resource";
  uint32_t context_id = 0xFFFFFFFFu;
  bool has_ctx_id = false;
  if (rd->context) {
    if (cuptiGetContextId(rd->context, &context_id) == CUPTI_SUCCESS) {
      has_ctx_id = true;
    }
  }
  std::ostringstream os;
  os << "{\"kind\":\"resource_event\",\"cbid\":" << static_cast<uint32_t>(cbid);
  switch (cbid) {
    case CUPTI_CBID_RESOURCE_CONTEXT_CREATED:
      event_name = "context_created";
      break;
    case CUPTI_CBID_RESOURCE_CONTEXT_DESTROY_STARTING:
      event_name = "context_destroy_starting";
      break;
    case CUPTI_CBID_RESOURCE_STREAM_CREATED:
      event_name = "stream_created";
      os << ",\"stream\":"
         << json_string(hex_u64(reinterpret_cast<uint64_t>(rd->resourceHandle.stream)));
      break;
    case CUPTI_CBID_RESOURCE_STREAM_DESTROY_STARTING:
      event_name = "stream_destroy_starting";
      os << ",\"stream\":"
         << json_string(hex_u64(reinterpret_cast<uint64_t>(rd->resourceHandle.stream)));
      break;
    case CUPTI_CBID_RESOURCE_CU_INIT_FINISHED:
      event_name = "cu_init_finished";
      break;
    case CUPTI_CBID_RESOURCE_MODULE_LOADED:
    case CUPTI_CBID_RESOURCE_MODULE_UNLOAD_STARTING: {
      event_name = (cbid == CUPTI_CBID_RESOURCE_MODULE_LOADED) ? "module_loaded"
                                                               : "module_unload_starting";
      if (rd->resourceDescriptor) {
        const auto* md =
            static_cast<const CUpti_ModuleResourceData*>(rd->resourceDescriptor);
        os << ",\"module_id\":" << md->moduleId
           << ",\"cubin_size\":" << static_cast<uint64_t>(md->cubinSize);
      }
      break;
    }
    case CUPTI_CBID_RESOURCE_GRAPH_CREATED:
    case CUPTI_CBID_RESOURCE_GRAPH_DESTROY_STARTING:
    case CUPTI_CBID_RESOURCE_GRAPH_CLONED:
    case CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED:
    case CUPTI_CBID_RESOURCE_GRAPHNODE_CREATE_STARTING:
    case CUPTI_CBID_RESOURCE_GRAPHNODE_DESTROY_STARTING:
    case CUPTI_CBID_RESOURCE_GRAPHEXEC_CREATED:
    case CUPTI_CBID_RESOURCE_GRAPHEXEC_CREATE_STARTING:
    case CUPTI_CBID_RESOURCE_GRAPHEXEC_DESTROY_STARTING: {
      static const std::unordered_map<uint32_t, const char*>* names_ptr =
          new std::unordered_map<uint32_t, const char*> {
          {CUPTI_CBID_RESOURCE_GRAPH_CREATED, "graph_created"},
          {CUPTI_CBID_RESOURCE_GRAPH_DESTROY_STARTING, "graph_destroy_starting"},
          {CUPTI_CBID_RESOURCE_GRAPH_CLONED, "graph_cloned"},
          {CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED, "graph_node_created"},
          {CUPTI_CBID_RESOURCE_GRAPHNODE_CREATE_STARTING, "graph_node_create_starting"},
          {CUPTI_CBID_RESOURCE_GRAPHNODE_DESTROY_STARTING, "graph_node_destroy_starting"},
          {CUPTI_CBID_RESOURCE_GRAPHEXEC_CREATED, "graph_exec_created"},
          {CUPTI_CBID_RESOURCE_GRAPHEXEC_CREATE_STARTING, "graph_exec_create_starting"},
          {CUPTI_CBID_RESOURCE_GRAPHEXEC_DESTROY_STARTING, "graph_exec_destroy_starting"},
      };
      auto it = names_ptr->find(static_cast<uint32_t>(cbid));
      event_name = it == names_ptr->end() ? "graph_event" : it->second;
      if (rd->resourceDescriptor) {
        const auto* gd = static_cast<const CUpti_GraphData*>(rd->resourceDescriptor);
        os << ",\"graph\":" << json_string(hex_u64(reinterpret_cast<uint64_t>(gd->graph)))
           << ",\"original_graph\":"
           << json_string(hex_u64(reinterpret_cast<uint64_t>(gd->originalGraph)))
           << ",\"node\":" << json_string(hex_u64(reinterpret_cast<uint64_t>(gd->node)))
           << ",\"original_node\":"
           << json_string(hex_u64(reinterpret_cast<uint64_t>(gd->originalNode)))
           << ",\"node_type\":" << static_cast<uint32_t>(gd->nodeType)
           << ",\"dependency\":"
           << json_string(hex_u64(reinterpret_cast<uint64_t>(gd->dependency)))
           << ",\"graph_exec\":"
           << json_string(hex_u64(reinterpret_cast<uint64_t>(gd->graphExec)));
      }
      break;
    }
    default:
      event_name = "resource_" + std::to_string(cbid);
      break;
  }
  int rank = lookup_rank(static_cast<int>(getpid()));
  os << ",\"event\":" << json_string(event_name)
     << ",\"context_ptr\":"
     << json_string(hex_u64(reinterpret_cast<uint64_t>(rd->context)))
     << ",\"context_id\":" << (has_ctx_id ? std::to_string(context_id) : "null")
     << ",\"pid\":" << getpid() << ",\"tid\":" << gettid_fast()
     << ",\"tp_rank\":" << rank
     << ",\"wall_ns\":" << now_wall_ns() << ",\"mono_ns\":" << now_mono_ns()
     << ",\"semantic_scope\":" << json_string(current_scope()) << "}";
  emit_line(os.str());
  st->callback_resource_events.fetch_add(1, std::memory_order_relaxed);
}

void CUPTIAPI resource_callback(void* /*userdata*/, CUpti_CallbackDomain domain,
                                CUpti_CallbackId cbid, const void* cbdata);

void CUPTIAPI dispatch_callback(void* userdata, CUpti_CallbackDomain domain,
                                CUpti_CallbackId cbid, const void* cbdata) {
  if (domain == CUPTI_CB_DOMAIN_RESOURCE) {
    resource_callback(userdata, domain, cbid, cbdata);
  } else if (domain == CUPTI_CB_DOMAIN_DRIVER_API ||
             domain == CUPTI_CB_DOMAIN_RUNTIME_API) {
    api_callback(userdata, domain, cbid, cbdata);
  }
}

// ---------------------------------------------------------------------------
// cuBLAS / cuBLASLt interposition hooks
// ---------------------------------------------------------------------------
std::mutex g_cublas_mtx;

template <typename Fn>
Fn resolve_cublas(const char* name) {
  void* sym = dlsym(RTLD_NEXT, name);
  if (!sym) {
    // Some torch builds load libcublas through its soname; if RTLD_NEXT failed
    // because the caller is already resolved, try the explicit soname.
    void* h = dlopen("libcublas.so.13", RTLD_LAZY | RTLD_NOLOAD);
    if (!h) h = dlopen("libcublasLt.so.13", RTLD_LAZY | RTLD_NOLOAD);
    if (h) sym = dlsym(h, name);
  }
  return reinterpret_cast<Fn>(sym);
}

void emit_cublas_event(const char* api, bool exit_site, uint64_t handle,
                       size_t workspace_size, void* workspace, void* stream,
                       uint64_t m, uint64_t n, uint64_t k, int result) {
  CollectorState* st = g_state;
  if (!st) return;
  int rank = lookup_rank(static_cast<int>(getpid()));
  std::ostringstream os;
  os << "{\"kind\":\"cublas_hook\",\"api\":" << json_string(api)
     << ",\"site\":" << json_string(exit_site ? "exit" : "enter")
     << ",\"pid\":" << getpid() << ",\"tid\":" << gettid_fast()
     << ",\"tp_rank\":" << rank
     << ",\"handle\":" << json_string(hex_u64(handle))
     << ",\"workspace_ptr\":" << json_string(hex_u64(reinterpret_cast<uint64_t>(workspace)))
     << ",\"workspace_size\":" << workspace_size
     << ",\"stream\":" << json_string(hex_u64(reinterpret_cast<uint64_t>(stream)))
     << ",\"m\":" << m << ",\"n\":" << n << ",\"k\":" << k
     << ",\"result\":" << result
     << ",\"wall_ns\":" << now_wall_ns() << ",\"mono_ns\":" << now_mono_ns()
     << ",\"semantic_scope\":" << json_string(current_scope()) << "}";
  emit_line(os.str());
  st->cublas_events.fetch_add(1, std::memory_order_relaxed);
}

void finalize_impl();

}  // namespace

// ---------------------------------------------------------------------------
// Exported C API and public symbols (outside anonymous namespace)
// ---------------------------------------------------------------------------
extern "C" {

cublasStatus_t cublasCreate_v2(cublasHandle_t* handle) {
  using Fn = cublasStatus_t (*)(cublasHandle_t*);
  static Fn real = nullptr;
  if (!real) {
    std::lock_guard<std::mutex> lk(g_cublas_mtx);
    if (!real) real = resolve_cublas<Fn>("cublasCreate_v2");
  }
  emit_cublas_event("cublasCreate_v2", false, 0, 0, nullptr, nullptr, 0, 0, 0, 0);
  if (!real) return CUBLAS_STATUS_NOT_INITIALIZED;
  cublasStatus_t st = real(handle);
  emit_cublas_event("cublasCreate_v2", true, handle && *handle ? reinterpret_cast<uint64_t>(*handle) : 0,
                    0, nullptr, nullptr, 0, 0, 0, static_cast<int>(st));
  return st;
}

cublasStatus_t cublasDestroy_v2(cublasHandle_t handle) {
  using Fn = cublasStatus_t (*)(cublasHandle_t);
  static Fn real = nullptr;
  if (!real) {
    std::lock_guard<std::mutex> lk(g_cublas_mtx);
    if (!real) real = resolve_cublas<Fn>("cublasDestroy_v2");
  }
  emit_cublas_event("cublasDestroy_v2", false, reinterpret_cast<uint64_t>(handle), 0,
                    nullptr, nullptr, 0, 0, 0, 0);
  if (!real) return CUBLAS_STATUS_NOT_INITIALIZED;
  cublasStatus_t st = real(handle);
  emit_cublas_event("cublasDestroy_v2", true, reinterpret_cast<uint64_t>(handle), 0,
                    nullptr, nullptr, 0, 0, 0, static_cast<int>(st));
  return st;
}

cublasStatus_t cublasSetStream_v2(cublasHandle_t handle, cudaStream_t streamId) {
  using Fn = cublasStatus_t (*)(cublasHandle_t, cudaStream_t);
  static Fn real = nullptr;
  if (!real) {
    std::lock_guard<std::mutex> lk(g_cublas_mtx);
    if (!real) real = resolve_cublas<Fn>("cublasSetStream_v2");
  }
  emit_cublas_event("cublasSetStream_v2", true, reinterpret_cast<uint64_t>(handle), 0,
                    nullptr, streamId, 0, 0, 0, 0);
  if (!real) return CUBLAS_STATUS_NOT_INITIALIZED;
  return real(handle, streamId);
}

cublasStatus_t cublasSetWorkspace_v2(cublasHandle_t handle, void* workspace,
                                     size_t workspaceSizeInBytes) {
  using Fn = cublasStatus_t (*)(cublasHandle_t, void*, size_t);
  static Fn real = nullptr;
  if (!real) {
    std::lock_guard<std::mutex> lk(g_cublas_mtx);
    if (!real) real = resolve_cublas<Fn>("cublasSetWorkspace_v2");
  }
  emit_cublas_event("cublasSetWorkspace_v2", true, reinterpret_cast<uint64_t>(handle),
                    workspaceSizeInBytes, workspace, nullptr, 0, 0, 0, 0);
  if (!real) return CUBLAS_STATUS_NOT_INITIALIZED;
  return real(handle, workspace, workspaceSizeInBytes);
}

cublasStatus_t cublasSgemm_v2(cublasHandle_t handle, cublasOperation_t transa,
                              cublasOperation_t transb, int m, int n, int k,
                              const float* alpha, const float* A, int lda,
                              const float* B, int ldb, const float* beta,
                              float* C, int ldc) {
  using Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                int, int, int, const float*, const float*, int,
                                const float*, int, const float*, float*, int);
  static Fn real = nullptr;
  if (!real) {
    std::lock_guard<std::mutex> lk(g_cublas_mtx);
    if (!real) real = resolve_cublas<Fn>("cublasSgemm_v2");
  }
  if (!real) return CUBLAS_STATUS_NOT_INITIALIZED;
  cublasStatus_t st = real(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb,
                           beta, C, ldc);
  emit_cublas_event("cublasSgemm_v2", true, reinterpret_cast<uint64_t>(handle), 0,
                    nullptr, nullptr, static_cast<uint64_t>(m), static_cast<uint64_t>(n),
                    static_cast<uint64_t>(k), static_cast<int>(st));
  return st;
}

cublasStatus_t cublasGemmEx(cublasHandle_t handle, cublasOperation_t transa,
                            cublasOperation_t transb, int m, int n, int k,
                            const void* alpha, const void* A, cudaDataType Atype,
                            int lda, const void* B, cudaDataType Btype, int ldb,
                            const void* beta, void* C, cudaDataType Ctype, int ldc,
                            cublasComputeType_t computeType, cublasGemmAlgo_t algo) {
  using Fn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
                                int, int, int, const void*, const void*, cudaDataType,
                                int, const void*, cudaDataType, int, const void*, void*,
                                cudaDataType, int, cublasComputeType_t, cublasGemmAlgo_t);
  static Fn real = nullptr;
  if (!real) {
    std::lock_guard<std::mutex> lk(g_cublas_mtx);
    if (!real) real = resolve_cublas<Fn>("cublasGemmEx");
  }
  if (!real) return CUBLAS_STATUS_NOT_INITIALIZED;
  cublasStatus_t st = real(handle, transa, transb, m, n, k, alpha, A, Atype, lda, B,
                           Btype, ldb, beta, C, Ctype, ldc, computeType, algo);
  emit_cublas_event("cublasGemmEx", true, reinterpret_cast<uint64_t>(handle), 0,
                    nullptr, nullptr, static_cast<uint64_t>(m), static_cast<uint64_t>(n),
                    static_cast<uint64_t>(k), static_cast<int>(st));
  return st;
}

cublasStatus_t cublasLtCreate(cublasLtHandle_t* lightHandle) {
  using Fn = cublasStatus_t (*)(cublasLtHandle_t*);
  static Fn real = nullptr;
  if (!real) {
    std::lock_guard<std::mutex> lk(g_cublas_mtx);
    if (!real) real = resolve_cublas<Fn>("cublasLtCreate");
  }
  emit_cublas_event("cublasLtCreate", false, 0, 0, nullptr, nullptr, 0, 0, 0, 0);
  if (!real) return CUBLAS_STATUS_NOT_INITIALIZED;
  cublasStatus_t st = real(lightHandle);
  emit_cublas_event("cublasLtCreate", true,
                    lightHandle && *lightHandle ? reinterpret_cast<uint64_t>(*lightHandle) : 0,
                    0, nullptr, nullptr, 0, 0, 0, static_cast<int>(st));
  return st;
}

cublasStatus_t cublasLtDestroy(cublasLtHandle_t lightHandle) {
  using Fn = cublasStatus_t (*)(cublasLtHandle_t);
  static Fn real = nullptr;
  if (!real) {
    std::lock_guard<std::mutex> lk(g_cublas_mtx);
    if (!real) real = resolve_cublas<Fn>("cublasLtDestroy");
  }
  emit_cublas_event("cublasLtDestroy", true, reinterpret_cast<uint64_t>(lightHandle), 0,
                    nullptr, nullptr, 0, 0, 0, 0);
  if (!real) return CUBLAS_STATUS_NOT_INITIALIZED;
  return real(lightHandle);
}

cublasStatus_t cublasLtMatmul(cublasLtHandle_t lightHandle,
                              cublasLtMatmulDesc_t computeDesc, const void* alpha,
                              const void* A, cublasLtMatrixLayout_t Adesc, const void* B,
                              cublasLtMatrixLayout_t Bdesc, const void* beta,
                              const void* C, cublasLtMatrixLayout_t Cdesc, void* D,
                              cublasLtMatrixLayout_t Ddesc,
                              const cublasLtMatmulAlgo_t* algo, void* workspace,
                              size_t workspaceSizeInBytes, cudaStream_t stream) {
  using Fn = cublasStatus_t (*)(cublasLtHandle_t, cublasLtMatmulDesc_t, const void*,
                                const void*, cublasLtMatrixLayout_t, const void*,
                                cublasLtMatrixLayout_t, const void*, const void*,
                                cublasLtMatrixLayout_t, void*, cublasLtMatrixLayout_t,
                                const cublasLtMatmulAlgo_t*, void*, size_t,
                                cudaStream_t);
  static Fn real = nullptr;
  if (!real) {
    std::lock_guard<std::mutex> lk(g_cublas_mtx);
    if (!real) real = resolve_cublas<Fn>("cublasLtMatmul");
  }
  if (!real) return CUBLAS_STATUS_NOT_INITIALIZED;
  cublasStatus_t st = real(lightHandle, computeDesc, alpha, A, Adesc, B, Bdesc, beta,
                           C, Cdesc, D, Ddesc, algo, workspace, workspaceSizeInBytes,
                           stream);
  emit_cublas_event("cublasLtMatmul", true, reinterpret_cast<uint64_t>(lightHandle),
                    workspaceSizeInBytes, workspace, stream, 0, 0, 0,
                    static_cast<int>(st));
  return st;
}

static volatile sig_atomic_t g_term_handler_installed = 0;
static int g_term_pipe[2] = {-1, -1};

static void sgmem_term_handler(int sig) {
  if (g_term_pipe[1] >= 0) {
    char c = static_cast<char>(sig);
    ssize_t r = ::write(g_term_pipe[1], &c, 1);
    (void)r;
  }
}

void install_worker_term_handler() {
  if (g_term_handler_installed) return;
  if (pipe(g_term_pipe) != 0) {
    g_term_pipe[0] = g_term_pipe[1] = -1;
    // Fallback: direct handler (best effort).
    struct sigaction sa;
    std::memset(&sa, 0, sizeof(sa));
    sa.sa_handler = [](int sig) { finalize_impl(); signal(sig, SIG_DFL); raise(sig); };
    sigemptyset(&sa.sa_mask);
    sigaction(SIGTERM, &sa, nullptr);
    g_term_handler_installed = 1;
    return;
  }
  int flags = fcntl(g_term_pipe[1], F_GETFL, 0);
  if (flags >= 0) fcntl(g_term_pipe[1], F_SETFL, flags | O_NONBLOCK);
  struct sigaction sa;
  std::memset(&sa, 0, sizeof(sa));
  sa.sa_handler = sgmem_term_handler;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = SA_RESTART;
  sigaction(SIGTERM, &sa, nullptr);
  sigaction(SIGINT, &sa, nullptr);
  sigaction(SIGQUIT, &sa, nullptr);
  g_term_handler_installed = 1;
  std::thread([]() {
    char c = 0;
    ssize_t n = 0;
    do {
      n = ::read(g_term_pipe[0], &c, 1);
    } while (n < 0 && errno == EINTR);
    if (n <= 0) return;
    finalize_impl();
    int sig = static_cast<unsigned char>(c);
    signal(sig, SIG_DFL);
    raise(sig);
  }).detach();
}

void sgmem_cupti_scope(const char* scope) {
  CollectorState* st = g_state;
  if (!st || !st->started.load(std::memory_order_relaxed)) return;
  if (scope && std::strstr(scope, "scheduler_process_start") != nullptr) {
    install_worker_term_handler();
  }
  std::string s = scope ? scope : "unscoped";
  {
    std::lock_guard<std::mutex> lk(st->scope_mtx);
    st->current_scope = s;
  }
  uint64_t tsp = 0;
  bool ok = (cuptiGetTimestamp(&tsp) == CUPTI_SUCCESS);
  uint64_t wall = now_wall_ns();
  uint64_t mono = now_mono_ns();
  int64_t offset = st->calibration_offset_ns;
  if (ok) {
    offset = static_cast<int64_t>(wall) - static_cast<int64_t>(tsp);
    st->calibration_offset_ns = offset;
    st->calibration_ok = true;
  }
  emit_line(scope_line(s, wall, mono, tsp, ok, offset));
  st->scope_events.fetch_add(1, std::memory_order_relaxed);
}

void sgmem_cupti_flush(const char* reason) {
  CollectorState* st = g_state;
  if (!st || !st->started.load(std::memory_order_relaxed) ||
      st->finalized.load(std::memory_order_relaxed)) {
    return;
  }
  CUptiResult fr = cuptiActivityFlushAll(0);
  size_t dropped = 0;
  CUptiResult dr = cuptiActivityGetNumDroppedRecords(nullptr, 0, &dropped);
  if (dr != CUPTI_SUCCESS) dropped = 0;
  uint64_t total_dropped = 0;
  if (dr == CUPTI_SUCCESS) {
    total_dropped = st->dropped_records_total.fetch_add(dropped, std::memory_order_relaxed) + dropped;
  }
  std::ostringstream os;
  os << "{\"kind\":\"collector_flush\",\"pid\":" << st->pid
     << ",\"reason\":" << json_string(reason ? reason : "")
     << ",\"wall_ns\":" << now_wall_ns()
     << ",\"mono_ns\":" << now_mono_ns()
     << ",\"flush_result\":" << json_string(cupti_result_name(fr))
     << ",\"dropped_this_call\":" << dropped
     << ",\"dropped_total\":" << total_dropped
     << ",\"memory_records\":" << st->memory_records.load()
     << ",\"activity_records\":" << st->activity_records.load()
     << ",\"buffers_completed\":" << st->buffers_completed.load()
     << "}";
  emit_line(os.str());
  {
    std::lock_guard<std::mutex> lock(st->out_mtx);
    flush_output_locked(st, true);
  }
}

int sgmem_cupti_is_enabled(void) {
  return (g_state && g_state->started.load(std::memory_order_relaxed)) ? 1 : 0;
}

int sgmem_cupti_finalize(void);

int sgmem_cupti_start_with_dir(const char* out_dir);

}  // extern "C"

namespace {
void finalize_impl();
void atexit_handler() { finalize_impl(); }
}  // namespace

extern "C" int sgmem_cupti_start_with_dir(const char* out_dir) {
  if (out_dir && *out_dir) {
    setenv("SGMEM_CUPTI_ENABLE", "1", 1);
    setenv("SGMEM_CUPTI_OUT_DIR", out_dir, 1);
  }
  std::lock_guard<std::mutex> lk(g_start_mtx);
  if (g_state && g_state->started.load()) return 1;
  CollectorState* st = new CollectorState();
  g_state = st;
  st->enabled = true;
  st->stacks = env_truthy("SGMEM_CUPTI_STACKS", true);
  st->alloc_source = env_truthy("SGMEM_CUPTI_ALLOCATION_SOURCE", true);
  st->api_trace = env_truthy("SGMEM_CUPTI_API_TRACE", true);
  st->pid = getpid();
  st->out_dir = env_or_empty("SGMEM_CUPTI_OUT_DIR");
  if (st->out_dir.empty()) st->out_dir = ".";
  st->raw_dir = st->out_dir + "/raw";
  ::mkdir(st->out_dir.c_str(), 0755);
  ::mkdir(st->raw_dir.c_str(), 0755);
  st->log_path = st->raw_dir + "/native_" + std::to_string(st->pid) + ".jsonl";
  st->log_fd = ::open(st->log_path.c_str(), O_CREAT | O_WRONLY | O_APPEND | O_CLOEXEC, 0644);
  if (st->log_fd < 0) {
    return 0;
  }
  if (const char* r = std::getenv("SGMEM_CUPTI_TP_RANK")) {
    if (*r) st->env_tp_rank = std::atoi(r);
  }
  if (st->env_tp_rank < 0) {
    if (const char* r = std::getenv("RANK")) {
      if (*r) st->env_tp_rank = std::atoi(r);
    }
  }
  if (st->env_tp_rank < 0) {
    if (const char* r = std::getenv("LOCAL_RANK")) {
      if (*r) st->env_tp_rank = std::atoi(r);
    }
  }
  st->start_wall_ns = now_wall_ns();
  st->start_mono_ns = now_mono_ns();

  cuptiGetVersion(&st->cupti_version);
  cuptiGetTimestamp(&st->start_cupti_ts);
  st->start_cupti_ts_ok = (cuptiGetTimestamp(&st->start_cupti_ts) == CUPTI_SUCCESS);
  {
    std::lock_guard<std::mutex> lk(st->scope_mtx);
    st->current_scope = "collector_constructed";
  }
  // Establish initial clock calibration before CUDA context exists.
  {
    std::lock_guard<std::mutex> lk(st->scope_mtx);
    estimate_epoch_offset_locked(st);
  }

  {
    std::lock_guard<std::mutex> lk(st->pool_mtx);
    for (size_t i = 0; i < 8; ++i) {
      uint8_t* buf = static_cast<uint8_t*>(std::malloc(kActivityBufferSize));
      if (buf) {
        st->free_buffers.push_back({buf, kActivityBufferSize});
        st->buffers_allocated.fetch_add(1, std::memory_order_relaxed);
      }
    }
  }
  st->started.store(true, std::memory_order_release);

  // Emit metadata first.
  {
    std::string comm = read_file_trimmed("/proc/self/comm");
    std::string cmdline = read_file_trimmed("/proc/self/cmdline", 2048);
    for (auto& c : cmdline) {
      if (c == '\0') c = ' ';
    }
    int rank = lookup_rank(static_cast<int>(st->pid));
    std::ostringstream os;
    os << "{\"kind\":\"collector_meta\",\"schema\":\"sgmem.native.raw.v1\""
       << ",\"pid\":" << st->pid << ",\"ppid\":" << getppid()
       << ",\"tp_rank\":" << rank
       << ",\"start_wall_ns\":" << st->start_wall_ns
       << ",\"start_mono_ns\":" << st->start_mono_ns
       << ",\"cupti_version\":" << st->cupti_version
       << ",\"cupti_ts_start\":" << st->start_cupti_ts
       << ",\"cupti_ts_start_ok\":" << (st->start_cupti_ts_ok ? "true" : "false")
       << ",\"calibration_ok\":" << (st->calibration_ok ? "true" : "false")
       << ",\"calibration_offset_ns\":" << st->calibration_offset_ns
       << ",\"stacks\":" << (st->stacks ? "true" : "false")
       << ",\"allocation_source\":" << (st->alloc_source ? "true" : "false")
       << ",\"api_trace\":" << (st->api_trace ? "true" : "false")
       << ",\"process_name\":" << json_string(comm)
       << ",\"cmdline\":" << json_string(cmdline)
       << ",\"cuda_visible_devices\":" << json_string(env_or_empty("CUDA_VISIBLE_DEVICES"))
       << ",\"gpu_uuids_env\":" << json_string(env_or_empty("SGMEM_CUPTI_GPU_UUIDS"))
       << ",\"log_path\":" << json_string(st->log_path) << "}";
    emit_line(os.str());
  }

  // Register activity callbacks and enable required kinds.
  std::vector<std::string> enable_errors;
  auto record_cupti_result = [&](const char* what, CUptiResult r) {
    if (r != CUPTI_SUCCESS) {
      enable_errors.push_back(std::string(what) + ": " + cupti_result_name(r));
    }
  };
  if (!st->activity_registered) {
    CUptiResult r = cuptiActivityRegisterCallbacks(buffer_requested, buffer_completed);
    record_cupti_result("cuptiActivityRegisterCallbacks", r);
    st->activity_registered = (r == CUPTI_SUCCESS);
  }
  const std::pair<const char*, CUpti_ActivityKind> kinds[] = {
      {"MEMORY2", CUPTI_ACTIVITY_KIND_MEMORY2},
      {"MEMORY_POOL", CUPTI_ACTIVITY_KIND_MEMORY_POOL},
      {"DRIVER", CUPTI_ACTIVITY_KIND_DRIVER},
      {"RUNTIME", CUPTI_ACTIVITY_KIND_RUNTIME},
      {"CONTEXT", CUPTI_ACTIVITY_KIND_CONTEXT},
      {"EXTERNAL_CORRELATION", CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION},
  };
  for (const auto& k : kinds) {
    CUptiResult r = cuptiActivityEnable(k.second);
    record_cupti_result((std::string("cuptiActivityEnable(") + k.first + ")").c_str(), r);
  }
  if (st->alloc_source) {
    CUptiResult r = cuptiActivityEnableAllocationSource(1);
    record_cupti_result("cuptiActivityEnableAllocationSource", r);
  }

  // Subscribe to driver/runtime/resource callbacks.
  CUptiResult subr = cuptiSubscribe(&st->subscriber, dispatch_callback, nullptr);
  record_cupti_result("cuptiSubscribe", subr);
  st->subscribed = (subr == CUPTI_SUCCESS);
  if (st->subscribed) {
    for (uint32_t cbid : driver_cbids()) {
      CUptiResult r = cuptiEnableCallback(1, st->subscriber, CUPTI_CB_DOMAIN_DRIVER_API, cbid);
      if (r != CUPTI_SUCCESS) {
        // Some callback IDs are aliases/not present on all platforms; only log non-benign errors.
        if (r != CUPTI_ERROR_INVALID_PARAMETER) {
          enable_errors.push_back("enable driver cbid " + std::to_string(cbid) + ": " +
                                  cupti_result_name(r));
        }
      }
    }
    for (uint32_t cbid : runtime_cbids()) {
      CUptiResult r = cuptiEnableCallback(1, st->subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, cbid);
      if (r != CUPTI_SUCCESS && r != CUPTI_ERROR_INVALID_PARAMETER) {
        enable_errors.push_back("enable runtime cbid " + std::to_string(cbid) + ": " +
                                cupti_result_name(r));
      }
    }
    const std::vector<uint32_t> resource_cbids = {
        CUPTI_CBID_RESOURCE_CONTEXT_CREATED,
        CUPTI_CBID_RESOURCE_CONTEXT_DESTROY_STARTING,
        CUPTI_CBID_RESOURCE_STREAM_CREATED,
        CUPTI_CBID_RESOURCE_STREAM_DESTROY_STARTING,
        CUPTI_CBID_RESOURCE_CU_INIT_FINISHED,
        CUPTI_CBID_RESOURCE_MODULE_LOADED,
        CUPTI_CBID_RESOURCE_MODULE_UNLOAD_STARTING,
        CUPTI_CBID_RESOURCE_GRAPH_CREATED,
        CUPTI_CBID_RESOURCE_GRAPH_DESTROY_STARTING,
        CUPTI_CBID_RESOURCE_GRAPH_CLONED,
        CUPTI_CBID_RESOURCE_GRAPHNODE_CREATE_STARTING,
        CUPTI_CBID_RESOURCE_GRAPHNODE_CREATED,
        CUPTI_CBID_RESOURCE_GRAPHNODE_DESTROY_STARTING,
        CUPTI_CBID_RESOURCE_GRAPHEXEC_CREATE_STARTING,
        CUPTI_CBID_RESOURCE_GRAPHEXEC_CREATED,
        CUPTI_CBID_RESOURCE_GRAPHEXEC_DESTROY_STARTING,
    };
    for (uint32_t cbid : resource_cbids) {
      CUptiResult r = cuptiEnableCallback(1, st->subscriber, CUPTI_CB_DOMAIN_RESOURCE, cbid);
      if (r != CUPTI_SUCCESS && r != CUPTI_ERROR_INVALID_PARAMETER) {
        enable_errors.push_back("enable resource cbid " + std::to_string(cbid) + ": " +
                                cupti_result_name(r));
      }
    }
    // Keep the callback for module/graph resource events enabled; domain enable is
    // harmless and covers any additional resource callbacks present in this CUPTI.
    cuptiEnableDomain(1, st->subscriber, CUPTI_CB_DOMAIN_RESOURCE);
  }

  // Emit enable status (after metadata; same file).
  {
    std::ostringstream os;
    os << "{\"kind\":\"collector_enable\",\"pid\":" << st->pid
       << ",\"ok\":" << (enable_errors.empty() ? "true" : "false")
       << ",\"errors\":[";
    for (size_t i = 0; i < enable_errors.size(); ++i) {
      if (i) os << ",";
      os << json_string(enable_errors[i]);
    }
    os << "],\"allocation_source\":" << (st->alloc_source ? "true" : "false")
       << ",\"enabled_kinds\":[\"MEMORY2\",\"MEMORY_POOL\",\"DRIVER\",\"RUNTIME\",\"CONTEXT\",\"EXTERNAL_CORRELATION\"]"
       << "}";
    emit_line(os.str());
  }

  std::atexit(atexit_handler);
  return st->log_fd >= 0 ? 1 : 0;
}

extern "C" int sgmem_cupti_start(void) {
  return sgmem_cupti_start_with_dir(nullptr);
}

// Forward declaration for destructor registration.
namespace {
bool should_skip_process() {
  const std::string comm = read_file_trimmed("/proc/self/comm");
  static const std::unordered_set<std::string> skip = {
      "cc1plus", "cc1", "gcc", "g++", "as", "ld", "ld.bfd", "collect2",
      "nvcc", "ptxas", "cicc", "cudafe++", "fatbinary", "nvlink", "nvprune",
      "ncu", "nsys", "nsys-ui", "cmake", "make", "ninja",
  };
  if (skip.count(comm)) return true;
  if (comm.rfind("cc1", 0) == 0) return true;
  return false;
}

struct AutoStart {
  AutoStart() {
    if (env_truthy("SGMEM_CUPTI_ENABLE", false) && !should_skip_process()) {
      sgmem_cupti_start_with_dir(nullptr);
    }
  }
  ~AutoStart() { finalize_impl(); }
};
AutoStart g_auto_start;
}  // namespace

namespace {
void finalize_impl() {
  CollectorState* st = g_state;
  if (!st) return;
  bool expected = false;
  if (!st->finalized.compare_exchange_strong(expected, true)) return;
  st->stopping.store(true, std::memory_order_release);
  uint64_t flush_ok = 0;
  CUptiResult flush_res = CUPTI_SUCCESS;
  for (int i = 0; i < 2; ++i) {
    flush_res = cuptiActivityFlushAll(0);
    if (flush_res == CUPTI_SUCCESS) ++flush_ok;
  }
  // Some CUPTI versions deliver completed buffers asynchronously after flush.
  usleep(20000);
  size_t dropped = 0;
  CUptiResult drop_res = cuptiActivityGetNumDroppedRecords(nullptr, 0, &dropped);
  if (drop_res == CUPTI_SUCCESS) {
    st->dropped_records_total.fetch_add(dropped, std::memory_order_relaxed);
  }
  uint64_t flush_tsp = 0;
  bool flush_tsp_ok = (cuptiGetTimestamp(&flush_tsp) == CUPTI_SUCCESS);
  std::ostringstream os;
  os << "{\"kind\":\"collector_stop\",\"pid\":" << st->pid
     << ",\"stop_wall_ns\":" << now_wall_ns()
     << ",\"stop_mono_ns\":" << now_mono_ns()
     << ",\"flush_result\":" << json_string(cupti_result_name(flush_res))
     << ",\"flush_calls_ok\":" << flush_ok
     << ",\"flush_count\":" << st->flush_count.load()
     << ",\"dropped_records\":" << st->dropped_records_total.load()
     << ",\"dropped_query_result\":" << json_string(cupti_result_name(drop_res))
     << ",\"buffers_requested\":" << st->buffers_requested.load()
     << ",\"buffers_completed\":" << st->buffers_completed.load()
     << ",\"buffers_allocated\":" << st->buffers_allocated.load()
     << ",\"activity_records\":" << st->activity_records.load()
     << ",\"memory_records\":" << st->memory_records.load()
     << ",\"pool_records\":" << st->pool_records.load()
     << ",\"context_records\":" << st->context_records.load()
     << ",\"external_records\":" << st->external_records.load()
     << ",\"api_records_total\":" << st->api_records_total.load()
     << ",\"api_records_written\":" << st->api_records_written.load()
     << ",\"other_records\":" << st->other_records.load()
     << ",\"callback_api_events\":" << st->callback_api_events.load()
     << ",\"callback_resource_events\":" << st->callback_resource_events.load()
     << ",\"cublas_events\":" << st->cublas_events.load()
     << ",\"scope_events\":" << st->scope_events.load()
     << ",\"writes\":" << st->writes.load()
     << ",\"write_bytes\":" << st->write_bytes.load()
     << ",\"final_cupti_ts\":" << flush_tsp
     << ",\"final_cupti_ts_ok\":" << (flush_tsp_ok ? "true" : "false")
     << ",\"calibration_offset_ns\":" << st->calibration_offset_ns
     << ",\"calibration_ok\":" << (st->calibration_ok ? "true" : "false")
     << "}";
  emit_line(os.str());
  {
    std::lock_guard<std::mutex> lock(st->out_mtx);
    flush_output_locked(st, true);
    if (st->log_fd >= 0) {
      ::close(st->log_fd);
      st->log_fd = -1;
    }
  }
  // Stop CUPTI's callback thread before static/library teardown so a late
  // buffer_completed cannot touch already-destroyed C++ objects.
  if (st->subscribed) {
    cuptiUnsubscribe(st->subscriber);
    st->subscriber = nullptr;
    st->subscribed = false;
  }
  cuptiFinalize();
}
}  // namespace

extern "C" int sgmem_cupti_finalize(void) {
  finalize_impl();
  return 0;
}
