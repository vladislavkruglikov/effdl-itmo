import json

import torch

from src.int4 import pack_weights


@torch.inference_mode()
def main():
    shape = (2048, 2048)
    group_size = 128
    gpu = torch.cuda.get_device_name()
    initial_bytes = torch.cuda.memory_allocated()

    weight = torch.randn(shape, dtype=torch.float16, device="cuda")
    fp16_bytes = weight.nbytes
    fp16_cuda_bytes = torch.cuda.memory_allocated() - initial_bytes

    packed, scales = pack_weights(weight, group_size)
    packed_bytes = packed.nbytes
    scale_bytes = scales.nbytes
    int4_bytes = packed_bytes + scale_bytes
    torch.cuda.synchronize()
    del weight
    int4_cuda_bytes = torch.cuda.memory_allocated() - initial_bytes

    print(json.dumps({
        "gpu": gpu,
        "shape": shape,
        "group_size": group_size,
        "fp16_weight_bytes": fp16_bytes,
        "packed_int4_weight_bytes": packed_bytes,
        "fp16_scale_bytes": scale_bytes,
        "int4_total_bytes": int4_bytes,
        "fp16_cuda_allocated_bytes": fp16_cuda_bytes,
        "int4_cuda_allocated_bytes": int4_cuda_bytes,
        "weight_compression": fp16_bytes / packed_bytes,
        "compression_with_scales": fp16_bytes / int4_bytes,
    }, indent=2))


if __name__ == "__main__":
    main()
