# nccl-graph-issue

This directory contains minimal reproducers for an NCCL hang that is sensitive to:

- `CUDA_DEVICE_MAX_CONNECTIONS`
- NCCL "first-use" (lazy init) behavior
- Whether the workload is executed via **CUDA Graph replay** or not

## Platform / environment
- **Platform**: NVIDIA GB200 on oci-hsg-cs-001 (single node)
- **Container**: `nvcr.io/nvidia/pytorch:25.12-py3`

## Repro structure
- **`00-customer-code-python/`**: Customer's original Python code (reference)

- **`01-hang-without-graph-python/`**: No CUDA Graph
  - **Case A (OK)**: warm up the `group1` communicator before the first real use:

    ```bash
    CUDA_DEVICE_MAX_CONNECTIONS=2 WARMUP_GROUP1=1 NCCL_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1 \
      python3 01-hang-without-graph-python/test.py
    ```

  - **Case B (HANG)**: no warmup; first-use/lazy-init path can hang:

    ```bash
    CUDA_DEVICE_MAX_CONNECTIONS=2 WARMUP_GROUP1=0 NCCL_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1 \
      python3 01-hang-without-graph-python/test.py
    ```

  - **Interpretation**: NCCL lazy initialization during first use can hang under low
    `CUDA_DEVICE_MAX_CONNECTIONS`.

- **`02-hang-with-graph-python/`**: CUDA Graph replay is involved
  - **Case A (OK)**: higher `CUDA_DEVICE_MAX_CONNECTIONS`:

    ```bash
    CUDA_DEVICE_MAX_CONNECTIONS=16 USE_CUDAGRAPH=1 NCCL_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1 \
      python3 02-hang-with-graph-python/test.py
    ```

  - **Case B (HANG)**: low `CUDA_DEVICE_MAX_CONNECTIONS` + CUDA Graph:

    ```bash
    CUDA_DEVICE_MAX_CONNECTIONS=4 USE_CUDAGRAPH=1 NCCL_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1 \
      python3 02-hang-with-graph-python/test.py
    ```

  - **Case C (OK)**: low `CUDA_DEVICE_MAX_CONNECTIONS` but **no** CUDA Graph:

    ```bash
    CUDA_DEVICE_MAX_CONNECTIONS=4 USE_CUDAGRAPH=0 NCCL_DEBUG=INFO CUDA_VISIBLE_DEVICES=0,1 \
      python3 02-hang-with-graph-python/test.py
    ```

- **`03-graph-can-delay-other-work/`**: Demonstrate that putting workload **B** into a CUDA Graph
  (burst replay submission) can significantly **delay** an independent workload **A** (launched
  from a separate host thread), even when A's first CUDA API call is not blocked.

  - **Why this exists (connection to `02-hang-with-graph-python/`)**:
    In `02`, `group0` work is replayed via CUDA Graph, while `group1` may hit NCCL first-use
    (lazy-init) concurrently. Under small `CUDA_DEVICE_MAX_CONNECTIONS`, Graph replay can change
    the submission/execution overlap so that `group0` occupies the limited driver/queue “progress
    capacity” for longer, and independent work becomes delayed. If the “delayed work” is NCCL
    `group1` lazy-init/progress (e.g., internal allocations/memsets/handshakes on NCCL streams),
    this delay can turn into a hang (progress starvation). `03` isolates the CUDA-side effect
    (Graph B delays independent A) without NCCL.

  - **Build**:

    ```bash
    cd 03-graph-can-delay-other-work && ./build.sh
    ```

  - **Two-case commands (b/c)**:
    - **b (connections small, graph)**:

      ```bash
      CUDA_DEVICE_MAX_CONNECTIONS=4 ./03-graph-can-delay-other-work/graph_delays_other_work --b-graph 1 \
        --b-streams 12 --b-ops 8000 --b-bytes $((512*1024*1024)) --b-replays 40 \
        --a-start-ms 1 --a-bytes $((1*1024*1024))
      ```

    - **c (connections small, no-graph)**:

      ```bash
      CUDA_DEVICE_MAX_CONNECTIONS=4 ./03-graph-can-delay-other-work/graph_delays_other_work --b-graph 0 \
        --b-streams 12 --b-ops 8000 --b-bytes $((512*1024*1024)) --b-replays 40 \
        --a-start-ms 1 --a-bytes $((1*1024*1024))
      ```

  - **Interpretation**: Compare the printed **`A start->A done`** time between `--b-graph 1` and
    `--b-graph 0` under the same `CUDA_DEVICE_MAX_CONNECTIONS`. On GB200, `--b-graph 1` can delay
    A by 10–100x relative to `--b-graph 0` for the same parameters, showing that Graph replay
    changes submission/execution overlap and can push other work later.


- **`04-hang-with-graph-cpp-mpi/`**: C++/CUDA + NCCL + MPI repro (similar shape to `02`)
  - **Build**:

    ```bash
    cd 04-hang-with-graph-cpp-mpi && ./build.sh
    ```

  - **Run (2 ranks via MPI)**:

    ```bash
    CUDA_VISIBLE_DEVICES=0,1 CUDA_DEVICE_MAX_CONNECTIONS=4 USE_CUDAGRAPH=0 NCCL_DEBUG=INFO \
      mpirun --allow-run-as-root -np 2 ./04-hang-with-graph-cpp-mpi/repro
    ```


    ```bash
    CUDA_VISIBLE_DEVICES=0,1 CUDA_DEVICE_MAX_CONNECTIONS=4 USE_CUDAGRAPH=1 NCCL_DEBUG=INFO \
      mpirun --allow-run-as-root -np 2 ./04-hang-with-graph-cpp-mpi/repro
    ```

  - **Note**: Unlike the Python repros (`01`/`02`), we have **not** been able to reliably reproduce
    a Graph-only hang in this C++/MPI version so far.
