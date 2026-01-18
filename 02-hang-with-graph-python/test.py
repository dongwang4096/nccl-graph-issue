import os



os.environ["NCCL_P2P_DISABLE"] = "1" 
os.environ["NCCL_SHM_DISABLE"] = "1" 
os.environ["NCCL_NET"] = "IB"
os.environ["NCCL_MNNVL_ENABLE"] = "0"


import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _group0_work(x: torch.Tensor, y: torch.Tensor, peer: int, group0, rounds: int = 1) -> None:
    for _ in range(rounds):
        x -= y
        reqs = dist.batch_isend_irecv(
            [
                dist.P2POp(dist.isend, x, peer, group0),
                dist.P2POp(dist.irecv, y, peer, group0),
            ]
        )
        for r in reqs:
            r.wait()
        x += y

def run(rank: int, world_size: int) -> None:
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    torch.cuda.set_device(local_rank)
    torch.set_default_device(f"cuda:{local_rank}")

    dist.init_process_group(
        backend="nccl",
        init_method="env://",
        rank=rank,
        world_size=world_size,
    )
    group0, group1 = dist.new_group([0, 1]), dist.new_group([0, 1])
    peer = 1 if rank == 0 else 0
    torch.manual_seed(42 + rank)
    x = torch.randn(10 ** 5)
    y = torch.empty(10 ** 5)
    send_info = torch.randn(2 * 10**8)
    recv_info = torch.empty(2 * 10**8)

    use_cudagraph = os.environ.get("USE_CUDAGRAPH", "0") == "1"

    group0_stream = torch.cuda.Stream()
    if use_cudagraph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(group0_stream):
            for i in range(2)[::-1]:
                if i == 0:
                    graph.capture_begin()
                _group0_work(x, y, peer, group0, rounds=9)
                if i == 0:
                    graph.capture_end()
    else:
        with torch.cuda.stream(group0_stream):
            _group0_work(x, y, peer, group0, rounds=9)
        torch.cuda.synchronize()


    if rank == 0:
        reqs = dist.batch_isend_irecv(
            [dist.P2POp(dist.isend, send_info, peer, group1)]
        )

    if use_cudagraph:
        graph.replay()
    else:
        _group0_work(x, y, peer, group0, rounds=9)
    if rank == 1:
        reqs = dist.batch_isend_irecv(
            [dist.P2POp(dist.irecv, recv_info, peer, group1)]
        )
    for r in reqs:
        r.wait()
    torch.cuda.synchronize()


    if use_cudagraph:
        del graph
    dist.destroy_process_group()
def main() -> None:
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29504")
    world_size = int(os.environ.get("WORLD_SIZE", "2"))


    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        run(int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]))
    else:
        mp.spawn(run, args=(world_size,), nprocs=world_size, join=True)
if __name__ == "__main__":
    main()