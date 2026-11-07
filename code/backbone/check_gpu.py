"""Validate BF16 forward/backward and NCCL; run with torchrun --nproc_per_node=8."""
import datetime
import os

import torch
import torch.distributed as dist


def main():
    rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(rank)
    assert torch.cuda.is_bf16_supported(), "BF16 is required"
    x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    loss = (x @ x.T).float().square().mean()
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(x.grad).all()
    if "RANK" in os.environ:
        dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=90),
                                device_id=torch.device("cuda", rank))
        value = torch.tensor([dist.get_rank() + 1.0], device="cuda")
        dist.all_reduce(value)
        size = dist.get_world_size()
        assert value.item() == size * (size + 1) / 2
        dist.destroy_process_group()
    torch.cuda.synchronize()
    print(f"GPU {rank}: {torch.cuda.get_device_name(rank)} BF16 forward/backward and communication OK", flush=True)


if __name__ == "__main__":
    main()
