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

- **`03-hang-with-graph-c++/`**: CUDA microbenchmark `graph_width_test.cu`
 