

#include <mpi.h>
#include <nccl.h>

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <chrono>
#include <vector>

// NVTX (optional): avoid depending on nvToolsExt.h being installed.
// We dlopen libnvToolsExt at runtime; if unavailable, NVTX calls become no-ops.
namespace nvtx_dyn {
using nvtxRangePushA_t = int (*)(const char*);
using nvtxRangePop_t = int (*)();

static nvtxRangePushA_t pushA = nullptr;
static nvtxRangePop_t pop = nullptr;
static void init() {
  static bool inited = false;
  if (inited) return;
  inited = true;
  void* h = dlopen("libnvToolsExt.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (!h) h = dlopen("libnvToolsExt.so", RTLD_LAZY | RTLD_LOCAL);
  if (!h) return;
  pushA = reinterpret_cast<nvtxRangePushA_t>(dlsym(h, "nvtxRangePushA"));
  pop = reinterpret_cast<nvtxRangePop_t>(dlsym(h, "nvtxRangePop"));
}

static inline void range_push(const char* name) {
  init();
  if (pushA) (void)pushA(name);
}
static inline void range_pop() {
  init();
  if (pop) (void)pop();
}
}  // namespace nvtx_dyn

static void die(const char* msg) {
  std::fprintf(stderr, "FATAL: %s\n", msg);
  std::fflush(stderr);
  std::abort();
}

static void checkCuda(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
    std::fflush(stderr);
    std::abort();
  }
}

static void checkNccl(ncclResult_t r, const char* what) {
  if (r != ncclSuccess) {
    std::fprintf(stderr, "NCCL error (%s): %s\n", what, ncclGetErrorString(r));
    std::fflush(stderr);
    std::abort();
  }
}

static double ms_since(double t0_s) {
  return (MPI_Wtime() - t0_s) * 1000.0;
}

static void sleep_ms(int ms) {
  if (ms <= 0) return;
  std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

static long long getenv_ll(const char* k, long long defv) {
  const char* v = std::getenv(k);
  if (!v || !*v) return defv;
  return std::atoll(v);
}

static bool getenv_bool(const char* k, bool defv) {
  const char* v = std::getenv(k);
  if (!v) return defv;
  return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0;
}

static void setenv_if_unset(const char* k, const char* v) {
  if (std::getenv(k) == nullptr) {
    ::setenv(k, v, 0);
  }
}

__global__ void add_kernel(float* x, const float* y, int n, float alpha) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] += alpha * y[i];
}

static void group0_work_one(float* x, float* y, int n, int peer, ncclComm_t comm0, cudaStream_t s, int rounds) {
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  for (int r = 0; r < rounds; ++r) {
    add_kernel<<<blocks, threads, 0, s>>>(x, y, n, -1.0f);
    checkCuda(cudaGetLastError(), "launch add_kernel(-)");

    checkNccl(ncclGroupStart(), "ncclGroupStart(comm0)");
    checkNccl(ncclSend(x, n, ncclFloat, peer, comm0, s), "ncclSend(comm0)");
    checkNccl(ncclRecv(y, n, ncclFloat, peer, comm0, s), "ncclRecv(comm0)");
    checkNccl(ncclGroupEnd(), "ncclGroupEnd(comm0)");

    add_kernel<<<blocks, threads, 0, s>>>(x, y, n, +1.0f);
    checkCuda(cudaGetLastError(), "launch add_kernel(+)");
  }
}

int main(int argc, char** argv) {

  setenv_if_unset("NCCL_P2P_DISABLE", "1");
  setenv_if_unset("NCCL_SHM_DISABLE", "1");
  setenv_if_unset("NCCL_NET", "IB");
  setenv_if_unset("NCCL_MNNVL_ENABLE", "0");

  MPI_Init(&argc, &argv);
  int rank = -1, world = -1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world);
  if (world != 2) {
    if (rank == 0) std::fprintf(stderr, "This repro expects world_size=2, got %d\n", world);
    MPI_Abort(MPI_COMM_WORLD, 2);
  }

  int nDev = 0;
  checkCuda(cudaGetDeviceCount(&nDev), "cudaGetDeviceCount");
  const int dev = rank % (nDev > 0 ? nDev : 1);
  checkCuda(cudaSetDevice(dev), "cudaSetDevice");

  const bool useGraph = getenv_bool("USE_CUDAGRAPH", false);
  const int peer = (rank == 0) ? 1 : 0;

  // Match Python defaults roughly, but keep the large buffer size configurable.
  const int x_elems = (int)getenv_ll("X_ELEMS", 100000);               // 1e5
  const long long info_elems = getenv_ll("INFO_ELEMS", 200000000LL);   // 2e8 (can be huge; override if OOM)
  const int rounds = (int)getenv_ll("ROUNDS", 9);
  const bool prep_memset_info = getenv_bool("PREP_MEMSET_INFO", false);
  const int graph_replays = (int)getenv_ll("GRAPH_REPLAYS", 1);
  // NOTE: comm0 uses a single CUDA stream (like the Python repro's group0_stream).
  // To mimic PyTorch/NCCL "first-use" behavior on a second communicator, optionally defer comm1 init
  // into the critical window. If ASYNC_COMM1=1, comm1 init+send/recv runs in a background host thread
  // so Graph replay can proceed while comm1 init is still waiting.
  const bool defer_comm1_init = getenv_bool("DEFER_COMM1_INIT", false);
  const bool async_comm1 = getenv_bool("ASYNC_COMM1", true);
  const int comm1_rank1_delay_ms = (int)getenv_ll("COMM1_RANK1_DELAY_MS", 0);


  ncclUniqueId id0{}, id1{};
  if (rank == 0) {
    checkNccl(ncclGetUniqueId(&id0), "ncclGetUniqueId(comm0)");
    checkNccl(ncclGetUniqueId(&id1), "ncclGetUniqueId(comm1)");
  }
  MPI_Bcast(&id0, sizeof(id0), MPI_BYTE, 0, MPI_COMM_WORLD);
  MPI_Bcast(&id1, sizeof(id1), MPI_BYTE, 0, MPI_COMM_WORLD);

  ncclComm_t comm0, comm1;
  checkNccl(ncclCommInitRank(&comm0, world, id0, rank), "ncclCommInitRank(comm0)");
  comm1 = nullptr;
  if (!defer_comm1_init) {
    checkNccl(ncclCommInitRank(&comm1, world, id1, rank), "ncclCommInitRank(comm1)");
  }

  cudaStream_t s0, s1;
  checkCuda(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking), "cudaStreamCreate(s0)");
  checkCuda(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking), "cudaStreamCreate(s1)");

  float *x = nullptr, *y = nullptr;
  checkCuda(cudaMalloc(&x, sizeof(float) * (size_t)x_elems), "cudaMalloc(x)");
  checkCuda(cudaMalloc(&y, sizeof(float) * (size_t)x_elems), "cudaMalloc(y)");
  checkCuda(cudaMemsetAsync(x, 0, sizeof(float) * (size_t)x_elems, s0), "memset x");
  checkCuda(cudaMemsetAsync(y, 0, sizeof(float) * (size_t)x_elems, s0), "memset y");

  float *send_info = nullptr, *recv_info = nullptr;
  checkCuda(cudaMalloc(&send_info, sizeof(float) * (size_t)info_elems), "cudaMalloc(send_info)");
  checkCuda(cudaMalloc(&recv_info, sizeof(float) * (size_t)info_elems), "cudaMalloc(recv_info)");
  if (prep_memset_info) {
    checkCuda(cudaMemsetAsync(send_info, 1, sizeof(float) * (size_t)info_elems, s1), "memset send_info");
    checkCuda(cudaMemsetAsync(recv_info, 0, sizeof(float) * (size_t)info_elems, s1), "memset recv_info");
    checkCuda(cudaStreamSynchronize(s1), "sync after info memset");
  }


  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graphExec = nullptr;
  if (useGraph) {
    // Mirror Python: warmup, then capture comm0 workload into a CUDA Graph.
    group0_work_one(x, y, x_elems, peer, comm0, s0, rounds);
    checkCuda(cudaStreamSynchronize(s0), "sync warmup comm0");

    checkCuda(cudaStreamBeginCapture(s0, cudaStreamCaptureModeGlobal), "begin capture");
    group0_work_one(x, y, x_elems, peer, comm0, s0, rounds);
    checkCuda(cudaStreamEndCapture(s0, &graph), "end capture");
    checkCuda(cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0), "graph instantiate");
  } else {
    group0_work_one(x, y, x_elems, peer, comm0, s0, rounds);
    checkCuda(cudaStreamSynchronize(s0), "sync pre critical comm0");
  }


  MPI_Barrier(MPI_COMM_WORLD);
  const double t_crit0 = MPI_Wtime();

  char nvtx_name[128];
  std::snprintf(nvtx_name, sizeof(nvtx_name), "nsys_capture:04:rank=%d:critical", rank);
  nvtx_dyn::range_push(nvtx_name);

  std::thread comm1_thread;
  auto comm1_rank0 = [&]() {
    // CUDA device selection is per-thread.
    checkCuda(cudaSetDevice(dev), "cudaSetDevice(comm1 thread rank0)");
    if (defer_comm1_init) {
      checkNccl(ncclCommInitRank(&comm1, world, id1, rank), "ncclCommInitRank(comm1 deferred)");
    }
    checkNccl(ncclGroupStart(), "ncclGroupStart(comm1 send)");
    checkNccl(ncclSend(send_info, info_elems, ncclFloat, peer, comm1, s1), "ncclSend(comm1)");
    checkNccl(ncclGroupEnd(), "ncclGroupEnd(comm1 send)");
    checkCuda(cudaStreamSynchronize(s1), "sync comm1 stream (rank0)");
  };
  auto comm1_rank1 = [&]() {
    // CUDA device selection is per-thread.
    checkCuda(cudaSetDevice(dev), "cudaSetDevice(comm1 thread rank1)");
    sleep_ms(comm1_rank1_delay_ms);
    if (defer_comm1_init) {
      checkNccl(ncclCommInitRank(&comm1, world, id1, rank), "ncclCommInitRank(comm1 deferred)");
    }
    checkNccl(ncclGroupStart(), "ncclGroupStart(comm1 recv)");
    checkNccl(ncclRecv(recv_info, info_elems, ncclFloat, peer, comm1, s1), "ncclRecv(comm1)");
    checkNccl(ncclGroupEnd(), "ncclGroupEnd(comm1 recv)");
    checkCuda(cudaStreamSynchronize(s1), "sync comm1 stream (rank1)");
  };

  if (rank == 0) {
    if (async_comm1) {
      comm1_thread = std::thread(comm1_rank0);
    } else {
      comm1_rank0();
    }
  }

  if (useGraph) {
    for (int i = 0; i < graph_replays; ++i) {
      checkCuda(cudaGraphLaunch(graphExec, s0), "graph launch");
    }
  } else {
    group0_work_one(x, y, x_elems, peer, comm0, s0, rounds);
  }

  if (rank == 1) {
    if (async_comm1) {
      comm1_thread = std::thread(comm1_rank1);
    } else {
      comm1_rank1();
    }
  }

  if (comm1_thread.joinable()) comm1_thread.join();
  // If comm1 was not async, the per-rank helpers already synchronized s1.
  if (async_comm1) {
    checkCuda(cudaStreamSynchronize(s1), "sync comm1 stream");
  }
  checkCuda(cudaStreamSynchronize(s0), "sync comm0 stream");
  checkCuda(cudaDeviceSynchronize(), "sync device after comm0/comm1");

  nvtx_dyn::range_pop();

  const double crit_ms = ms_since(t_crit0);
  double crit_ms_max = 0.0;
  MPI_Reduce(&crit_ms, &crit_ms_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  if (rank == 0) {
    std::fprintf(
        stderr,
        "[timing] USE_CUDAGRAPH=%d ROUNDS=%d GRAPH_REPLAYS=%d critical_ms_max=%.3f\n",
        (int)useGraph,
        rounds,
        graph_replays,
        crit_ms_max);
    std::fflush(stderr);
  }

  // Cleanup
  if (graphExec) cudaGraphExecDestroy(graphExec);
  if (graph) cudaGraphDestroy(graph);
  cudaFree(recv_info);
  cudaFree(send_info);
  cudaFree(y);
  cudaFree(x);
  cudaStreamDestroy(s1);
  cudaStreamDestroy(s0);
  if (comm1) ncclCommDestroy(comm1);
  ncclCommDestroy(comm0);

  MPI_Finalize();
  return 0;
}

