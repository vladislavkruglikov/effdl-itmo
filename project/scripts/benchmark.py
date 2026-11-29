import argparse
import csv
import sys

import torch
import triton
from triton.testing import do_bench

from src.int4 import _matmul_kernel, _pack_kernel, matmul_int4, pack_weights


LLAMA_WEIGHTS = {
    "q/o": (2048, 2048),
    "k/v": (512, 2048),
    "gate/up": (8192, 2048),
    "down": (2048, 8192),
    "lm_head": (128256, 2048),
}
BATCH_TOKENS = (128, 512, 2048)


@torch.inference_mode()
def benchmark(group_size, seed):
    print(torch.cuda.get_device_name(), file=sys.stderr)
    torch.manual_seed(seed)
    for layer, (n, k) in LLAMA_WEIGHTS.items():
        weight = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
        weight_fp16 = weight.to(torch.float16)
        packed, scales = pack_weights(weight_fp16, group_size)
        pack_grid = scales.shape
        pack_args = (weight_fp16, packed, scales, n, k, group_size)
        pack_warps = _pack_kernel.best_config.num_warps
        pack_fixed_ms = do_bench(lambda: _pack_kernel.fn[pack_grid](*pack_args, num_warps=4))
        pack_ms = do_bench(lambda: _pack_kernel[pack_grid](*pack_args))
        weight_bytes = weight.nbytes
        for m in BATCH_TOKENS:
            x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
            out = x.new_empty((m, n))
            matmul_int4(x, packed, scales, group_size, out=out)
            best = _matmul_kernel.best_config
            fixed_grid = (triton.cdiv(m, 32), triton.cdiv(n, 32))
            fixed_ms = do_bench(lambda: _matmul_kernel.fn[fixed_grid](
                x, packed, scales, out, m, n, k, group_size, 32, num_warps=4, num_stages=1
            ))
            dense_ms = do_bench(lambda: torch.mm(x, weight.T, out=out))
            int4_ms = do_bench(lambda: matmul_int4(x, packed, scales, group_size, out=out))
            yield {
                "layers": layer,
                "tokens": m,
                "out_features": n,
                "in_features": k,
                "bf16_ms": round(dense_ms, 5),
                "int4_ms": round(int4_ms, 5),
                "int4_fixed32_ms": round(fixed_ms, 5),
                "matmul_block": best.kwargs["BLOCK"],
                "matmul_warps": best.num_warps,
                "pack_fixed4_ms": round(pack_fixed_ms, 5),
                "pack_ms": round(pack_ms, 5),
                "pack_warps": pack_warps,
                "speedup": round(dense_ms / int4_ms, 3),
                "dense_weight_bytes": weight_bytes,
                "packed_weight_bytes": packed.nbytes,
                "scale_bytes": scales.nbytes,
                "compression_with_scales": round(weight_bytes / (packed.nbytes + scales.nbytes), 4),
            }
            del x, out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group-size", type=int, default=128, choices=(32, 64, 128, 256))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = list(benchmark(args.group_size, args.seed))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
