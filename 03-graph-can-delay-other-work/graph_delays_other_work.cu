#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define CHECK_CUDA(call) do {                                                        \
  cudaError_t _e = (call);                                                           \
  if (_e != cudaSuccess) {                                                           \
    fprintf(stderr, "CUDA error %d (%s) at %s:%d: %s\n",                             \
            (int)_e, cudaGetErrorName(_e), __FILE__, __LINE__, cudaGetErrorString(_e)); \
    std::fflush(stderr);                                                             \
    std::exit(1);                                                                    \
  }                                                                                  \
} while (0)

static void usage(const char* argv0) {
  std::printf(
    "Usage: %s --b-graph 0|1\n"
    "           [--b-streams N] [--b-ops M] [--b-bytes BYTES] [--b-replays R]\n"
    "           [--a-start-ms MS] [--a-bytes BYTES]\n"
    "\n"
    "  --b-graph 0|1     0 = submit B normally (many API calls), 1 = capture+replay B as graph\n"
    "  --b-streams N     work streams for B (default 16)\n"
    "  --b-ops M         memset ops per stream per replay (default 2000)\n"
    "  --b-bytes BYTES   total bytes of B buffer (default 256MiB)\n"
    "  --b-replays R     number of replays (default 4)\n"
    "  --a-start-ms MS   when to start A thread after B starts submitting (default 5ms)\n"
    "  --a-bytes BYTES   bytes A memset touches (default 4MiB)\n",
    argv0
  );
}

static inline uint64_t now_ns() {
  return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
    std::chrono::steady_clock::now().time_since_epoch()).count();
}

__global__ void touch_kernel(unsigned char* p) {
  if (blockIdx.x == 0 && threadIdx.x == 0) p[0] ^= 1;
}

static void enqueue_B_one_replay(const std::vector<cudaStream_t>& b_s,
                                 unsigned char* d_b,
                                 size_t b_bytes,
                                 int b_ops) {
  const int b_streams = (int)b_s.size();
  size_t chunk = b_bytes / (size_t)b_streams;
  if (chunk < 256) chunk = 256;
  for (int s = 0; s < b_streams; s++) {
    unsigned char* base = d_b + (size_t)s * chunk;
    size_t bytes = (s == b_streams - 1) ? (b_bytes - (size_t)s * chunk) : chunk;
    size_t stride = bytes / 16;
    if (stride < 256) stride = 256;
    for (int op = 0; op < b_ops; op++) {
      size_t off = (size_t)(op % 16) * stride;
      size_t len = (stride < 4096) ? stride : 4096;
      if (off + len > bytes) len = bytes - off;
      CHECK_CUDA(cudaMemsetAsync(base + off, (op & 0xff), len, b_s[s]));
    }
  }
}

static void join_streams_to_ctrl(cudaStream_t ctrl,
                                 const std::vector<cudaStream_t>& streams,
                                 std::vector<cudaEvent_t>& events) {
  for (size_t i = 0; i < streams.size(); i++) {
    CHECK_CUDA(cudaEventRecord(events[i], streams[i]));
    CHECK_CUDA(cudaStreamWaitEvent(ctrl, events[i], 0));
  }
}

int main(int argc, char** argv) {
  int b_graph = -1;
  int b_streams = 16;
  int b_ops = 2000;
  size_t b_bytes = 256ull * 1024ull * 1024ull;
  int b_replays = 4;
  int a_start_ms = 5;
  size_t a_bytes = 4ull * 1024ull * 1024ull;

  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--b-graph") == 0 && i + 1 < argc) b_graph = std::atoi(argv[++i]);
    else if (strcmp(argv[i], "--b-streams") == 0 && i + 1 < argc) b_streams = std::atoi(argv[++i]);
    else if (strcmp(argv[i], "--b-ops") == 0 && i + 1 < argc) b_ops = std::atoi(argv[++i]);
    else if (strcmp(argv[i], "--b-bytes") == 0 && i + 1 < argc) b_bytes = (size_t)std::strtoull(argv[++i], nullptr, 10);
    else if (strcmp(argv[i], "--b-replays") == 0 && i + 1 < argc) b_replays = std::atoi(argv[++i]);
    else if (strcmp(argv[i], "--a-start-ms") == 0 && i + 1 < argc) a_start_ms = std::atoi(argv[++i]);
    else if (strcmp(argv[i], "--a-bytes") == 0 && i + 1 < argc) a_bytes = (size_t)std::strtoull(argv[++i], nullptr, 10);
    else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) { usage(argv[0]); return 0; }
    else { std::fprintf(stderr, "Unknown arg: %s\n", argv[i]); usage(argv[0]); return 2; }
  }
  if (b_graph != 0 && b_graph != 1) { usage(argv[0]); return 2; }
  if (b_streams < 1 || b_ops < 1 || b_replays < 1) { usage(argv[0]); return 2; }
  if (a_bytes == 0 || b_bytes == 0) { usage(argv[0]); return 2; }

  int device = 0;
  CHECK_CUDA(cudaSetDevice(device));
  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, device));
  const char* mc = std::getenv("CUDA_DEVICE_MAX_CONNECTIONS");
  std::printf("Device %d: %s\n", device, prop.name);
  std::printf("CUDA_DEVICE_MAX_CONNECTIONS=%s\n", mc ? mc : "<unset>");
  std::printf("B: graph=%d streams=%d ops=%d replays=%d bytes=%zu\n", b_graph, b_streams, b_ops, b_replays, b_bytes);
  std::printf("A: start_ms=%d bytes=%zu\n", a_start_ms, a_bytes);
  std::fflush(stdout);

  cudaStream_t b_ctrl;
  CHECK_CUDA(cudaStreamCreateWithFlags(&b_ctrl, cudaStreamNonBlocking));
  std::vector<cudaStream_t> b_s(b_streams);
  for (int i = 0; i < b_streams; i++) CHECK_CUDA(cudaStreamCreateWithFlags(&b_s[i], cudaStreamNonBlocking));
  std::vector<cudaEvent_t> b_done(b_streams);
  for (int i = 0; i < b_streams; i++) CHECK_CUDA(cudaEventCreateWithFlags(&b_done[i], cudaEventDisableTiming));

  cudaStream_t a_stream;
  CHECK_CUDA(cudaStreamCreateWithFlags(&a_stream, cudaStreamNonBlocking));

  unsigned char* d_b = nullptr;
  unsigned char* d_a = nullptr;
  CHECK_CUDA(cudaMalloc(&d_b, b_bytes));
  CHECK_CUDA(cudaMalloc(&d_a, a_bytes));

  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;

  if (b_graph) {
    cudaEvent_t cap_start;
    CHECK_CUDA(cudaEventCreateWithFlags(&cap_start, cudaEventDisableTiming));

    CHECK_CUDA(cudaStreamBeginCapture(b_ctrl, cudaStreamCaptureModeRelaxed));
    CHECK_CUDA(cudaEventRecord(cap_start, b_ctrl));
    for (int i = 0; i < b_streams; i++) CHECK_CUDA(cudaStreamWaitEvent(b_s[i], cap_start, 0));

    enqueue_B_one_replay(b_s, d_b, b_bytes, b_ops);
    join_streams_to_ctrl(b_ctrl, b_s, b_done);
    CHECK_CUDA(cudaStreamEndCapture(b_ctrl, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CHECK_CUDA(cudaEventDestroy(cap_start));
  }

  std::atomic<uint64_t> a_t_submit_start{0}, a_t_after_first_api{0}, a_t_done{0};
  std::atomic<bool> a_started{false};

  std::thread a_thread([&](){
    CHECK_CUDA(cudaSetDevice(device));
    a_started.store(true, std::memory_order_release);
    std::this_thread::sleep_for(std::chrono::milliseconds(a_start_ms));
    a_t_submit_start.store(now_ns(), std::memory_order_release);

    CHECK_CUDA(cudaMemsetAsync(d_a, 0, a_bytes, a_stream));
    a_t_after_first_api.store(now_ns(), std::memory_order_release);
    touch_kernel<<<1, 1, 0, a_stream>>>(d_a);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaStreamSynchronize(a_stream));
    a_t_done.store(now_ns(), std::memory_order_release);
  });

  uint64_t b_t0 = now_ns();
  while (!a_started.load(std::memory_order_acquire)) std::this_thread::yield();

  if (!b_graph) {
    for (int r = 0; r < b_replays; r++) {
      enqueue_B_one_replay(b_s, d_b, b_bytes, b_ops);
    }
  } else {
    for (int r = 0; r < b_replays; r++) {
      CHECK_CUDA(cudaGraphLaunch(exec, b_ctrl));
    }
  }

  CHECK_CUDA(cudaDeviceSynchronize());
  uint64_t b_t1 = now_ns();

  a_thread.join();

  auto ns_to_ms = [](uint64_t ns) -> double { return (double)ns / 1.0e6; };
  uint64_t t_submit = a_t_submit_start.load(std::memory_order_acquire);
  uint64_t t_after_api = a_t_after_first_api.load(std::memory_order_acquire);
  uint64_t t_done = a_t_done.load(std::memory_order_acquire);

  std::printf("B total wall time: %.3f ms\n", ns_to_ms(b_t1 - b_t0));
  std::printf("A timing:\n");
  std::printf("  A start->after first CUDA API (enqueue backpressure): %.3f ms\n",
              ns_to_ms(t_after_api - t_submit));
  std::printf("  A start->A done (includes GPU wait): %.3f ms\n",
              ns_to_ms(t_done - t_submit));
  std::fflush(stdout);

  if (b_graph) {
    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
  }
  CHECK_CUDA(cudaFree(d_a));
  CHECK_CUDA(cudaFree(d_b));

  CHECK_CUDA(cudaStreamDestroy(a_stream));
  for (int i = 0; i < b_streams; i++) CHECK_CUDA(cudaEventDestroy(b_done[i]));
  for (int i = 0; i < b_streams; i++) CHECK_CUDA(cudaStreamDestroy(b_s[i]));
  CHECK_CUDA(cudaStreamDestroy(b_ctrl));
  return 0;
}

