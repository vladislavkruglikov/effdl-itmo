import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .evaluate import load_model, load_prompt
from src.int4 import replace_linear_layers


VARIANTS = ("bf16", "int4", "int4_embed")


@torch.inference_mode()
def capture(variant, ids, path):
    torch.cuda.empty_cache()
    memory = torch.cuda.memory
    memory._record_memory_history(enabled="state", stacks="python")
    try:
        model = load_model()
        if variant != "bf16":
            replace_linear_layers(model, quantize_embeddings=variant == "int4_embed")
        ids = ids.cuda()
        torch.cuda.empty_cache()
        model(ids, use_cache=False)
        torch.cuda.synchronize()

        memory._record_memory_history(stacks="python", max_entries=100_000, clear_history=True)
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        output = model(ids, use_cache=False)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        del output
        torch.cuda.synchronize()
        with TemporaryDirectory(dir=path.parent) as temp:
            snapshot = Path(temp) / path.name
            memory._dump_snapshot(str(snapshot))
            snapshot.replace(path)
    finally:
        memory._record_memory_history(enabled=None)

    batch, length = ids.shape
    print(f"{path} | batch {batch} x {length} tokens | allocated before forward: {start} B | peak: {peak} B")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--row", type=int, default=3)
    parser.add_argument("--prompt-tokens", type=int)
    parser.add_argument("--output-dir", type=Path, default=Path("results/memory_profiles/pickle"))
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    ids, _ = load_prompt(args.prompt_tokens, start_row=args.row)
    ids = ids.repeat(args.batch_size, 1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_row{args.row}" if args.row != 3 else ""
    variants = (args.variant,) if args.variant else VARIANTS
    for variant in variants:
        path = args.output_dir / f"memory_{variant}_bs{args.batch_size}{suffix}.pickle"
        capture(variant, ids, path)


if __name__ == "__main__":
    main()
