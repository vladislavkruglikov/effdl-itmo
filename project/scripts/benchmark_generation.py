import argparse
import json
import random
import sys
from collections import defaultdict
from statistics import median

import torch

from .evaluate import load_model, load_prompt
from src.int4 import replace_linear_layers


SEED = 42
REPEATS = 3
WARMUPS = 2
VARIANTS = ("bf16", "int4")
SLOWDOWNS = {"prefill_ms": "prefill_slowdown", "tpot_ms": "decode_slowdown", "e2e_ms": "e2e_slowdown"}


def next_token(model, ids, cache=None):
    result = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    return result.logits[:, -1].argmax(dim=-1, keepdim=True), result.past_key_values


def generate(model, prompt, new_tokens):
    begin, split, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    for event in (begin, split, end):
        event.record()
    end.synchronize()

    begin.record()
    token, cache = next_token(model, prompt)
    split.record()
    for _ in range(new_tokens - 1):
        token, cache = next_token(model, token, cache)
    end.record()
    end.synchronize()

    return {
        "prefill_ms": begin.elapsed_time(split),
        "tpot_ms": split.elapsed_time(end) / (new_tokens - 1),
        "e2e_ms": begin.elapsed_time(end),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-tokens", type=int, nargs="+", default=[128])
    parser.add_argument("--new-tokens", type=int, nargs="+", default=[128, 256, 512])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1])
    parser.add_argument("--warmup-tokens", type=int, default=64)
    args = parser.parse_args()
    if min(args.batch_sizes) < 1 or min(args.new_tokens) < 2 or args.warmup_tokens < 2:
        parser.error("Use positive batch sizes and at least two generated tokens")
    args.new_tokens = list(dict.fromkeys(args.new_tokens))
    args.batch_sizes = list(dict.fromkeys(args.batch_sizes))

    inputs = {length: load_prompt(length)[0] for length in dict.fromkeys(args.prompt_tokens)}
    model = load_model()
    cases = [(batch, tokens) for batch in args.batch_sizes for tokens in args.new_tokens]
    order = cases * REPEATS
    random.Random(SEED).shuffle(order)
    runs = []
    comparison = []
    timings = defaultdict(list)

    for variant in VARIANTS:
        if variant == "int4":
            replace_linear_layers(model)
            torch.cuda.empty_cache()

        for length, prompt in inputs.items():
            print(f"{variant}: {length} input tokens", file=sys.stderr, flush=True)
            prompts = {batch: prompt.repeat(batch, 1).cuda() for batch in args.batch_sizes}
            for ids in prompts.values():
                for _ in range(WARMUPS):
                    generate(model, ids, args.warmup_tokens)

            for batch, tokens in order:
                result = generate(model, prompts[batch], tokens)
                timings[length, batch, tokens, variant].append(result)
                runs.append(dict(variant=variant, batch=batch, prompt_tokens=length,
                                 output_tokens=tokens, **result))

    for length in inputs:
        for batch, tokens in cases:
            row = {"batch": batch, "prompt_tokens": length, "output_tokens": tokens}
            for variant in VARIANTS:
                samples = timings[length, batch, tokens, variant]
                row[variant] = {metric: median(run[metric] for run in samples) for metric in SLOWDOWNS}
            for metric, slowdown in SLOWDOWNS.items():
                row[slowdown] = row["int4"][metric] / row["bf16"][metric]
            comparison.append(row)
    print(json.dumps({"runs": runs, "comparison": comparison}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
