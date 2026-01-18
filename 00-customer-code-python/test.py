import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
os.environ['CUDA_DEVICE_MAX_CONNECTIONS'] = '16'
def run(rank: int, world_size: int) -> None:
    torch.cuda.set_device(rank)
    torch.set_default_device(f"cuda:{rank}")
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
    graph = torch.cuda.CUDAGraph()
    graph_stream = torch.cuda.Stream()
    temp_stream = torch.cuda.Stream(priority=1)
    with torch.cuda.stream(graph_stream):
        for i in range(2)[::-1]:
            if i == 0:
                graph.capture_begin()
            for _ in range(9):
                x -= y
                reqs = dist.batch_isend_irecv([
                    dist.P2POp(dist.isend, x, peer, group0),
                    dist.P2POp(dist.irecv, y, peer, group0),
                ])
                for r in reqs:
                    r.wait()
                x += y
            if i == 0:
                graph.capture_end()
    schedule = torch.profiler.schedule(wait=0, warmup=3, active=1, repeat=1)
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        schedule=schedule,
    ) as prof:
        print("start replay...")
        for i in range(4):
            if rank == 0:
                reqs = dist.batch_isend_irecv(
                    [dist.P2POp(dist.isend, send_info, peer, group1)]
                )
            graph.replay()
            if rank == 1:
                reqs = dist.batch_isend_irecv(
                    [dist.P2POp(dist.irecv, recv_info, peer, group1)]
                )
            for r in reqs:
                r.wait()
            torch.cuda.synchronize()
            prof.step()
            print("finish step", i)
    prof.export_chrome_trace(f"./trace/trace_{rank}.json")
    del graph
    dist.destroy_process_group()
def main() -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29504"
    world_size = 2
    mp.spawn(run, args=(world_size,), nprocs=world_size, join=True)
if __name__ == "__main__":
    main()
