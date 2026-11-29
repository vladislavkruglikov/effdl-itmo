import argparse
import gc
import json
import math
import sys

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.int4 import replace_linear_layers


MODEL_ID = "unsloth/Llama-3.2-1B-Instruct"
DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"


def load_wikitext():
    return load_dataset(DATASET_ID, DATASET_CONFIG, split="test")


def load_model():
    return AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).cuda().eval()


def load_prompt(prompt_tokens, start_row=3):
    if prompt_tokens is not None and prompt_tokens < 1:
        raise ValueError("Prompt length must be positive")
    dataset = load_wikitext()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if prompt_tokens is None:
        text = dataset[start_row]["text"]
        if not text.strip():
            raise ValueError(f"WikiText-2 row {start_row} is empty")
        return tokenizer(text, return_tensors="pt").input_ids, start_row

    texts = []
    for row in range(start_row, len(dataset)):
        texts.append(dataset[row]["text"])
        ids = tokenizer("".join(texts), return_tensors="pt").input_ids
        if ids.size(1) >= prompt_tokens:
            return ids[:, :prompt_tokens].contiguous(), row
    raise ValueError(f"Could not build a prompt of {prompt_tokens} tokens")


def model_storage_bytes(model):
    storages = {tensor.untyped_storage() for tensor in (*model.parameters(), *model.buffers())}
    return sum(storage.nbytes() for storage in storages)


@torch.inference_mode()
def evaluate(model, records):
    seen_lengths = set()
    duration_ms = 0.0
    peak_cuda_allocated_bytes = 0
    total_nll = 0.0
    total_record_ppl = 0.0
    input_tokens = sum(x.numel() for x in records)
    scored_tokens = input_tokens - len(records)
    begin = torch.cuda.Event(enable_timing=True)
    finish = torch.cuda.Event(enable_timing=True)

    for index, ids in enumerate(records, 1):
        x = ids.to("cuda")
        length = x.numel()
        if length not in seen_lengths:
            model(x, use_cache=False)
            torch.cuda.synchronize()
            seen_lengths.add(length)

        torch.cuda.reset_peak_memory_stats()
        begin.record()
        logits = model(x, use_cache=False).logits
        finish.record()
        finish.synchronize()
        duration_ms += begin.elapsed_time(finish)
        peak_cuda_allocated_bytes = max(peak_cuda_allocated_bytes, torch.cuda.max_memory_allocated())

        nll = F.cross_entropy(logits[0, :-1].float(), x[0, 1:], reduction="sum").item()
        total_nll += nll
        total_record_ppl += math.exp(nll / (length - 1))
        del logits
        if index % 250 == 0:
            print(f"{index}/{len(records)} records", file=sys.stderr, flush=True)

    return {
        "perplexity": total_record_ppl / len(records),
        "token_weighted_perplexity": math.exp(total_nll / scored_tokens),
        "scored_tokens": scored_tokens,
        "forward_tokens": input_tokens,
        "forward_seconds": duration_ms / 1000,
        "forward_tokens_per_second": input_tokens * 1000 / duration_ms,
        "model_storage_bytes": model_storage_bytes(model),
        "peak_cuda_allocated_bytes": peak_cuda_allocated_bytes,
    }


def main():
    parser = argparse.ArgumentParser()
    groups = parser.add_mutually_exclusive_group()
    choices = (32, 64, 128, 256)
    groups.add_argument("--group-size", type=int, default=128, choices=choices)
    groups.add_argument("--group-sizes", type=int, nargs="+", choices=choices)
    embeddings = parser.add_mutually_exclusive_group()
    embeddings.add_argument("--compare-embeddings", action="store_true")
    embeddings.add_argument("--quantize-embeddings", action="store_true")
    parser.add_argument("--limit-samples", type=int)
    args = parser.parse_args()
    group_sizes = list(dict.fromkeys(args.group_sizes or [args.group_size]))
    embedding_modes = (False, True) if args.compare_embeddings else (args.quantize_embeddings,)
    configurations = [(size, quantize) for quantize in embedding_modes for size in group_sizes]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    texts = [text for text in load_wikitext()["text"] if text.strip()][:args.limit_samples]
    records = [tokenizer(text, return_tensors="pt").input_ids for text in texts]
    lengths = [ids.numel() for ids in records]
    if not lengths or min(lengths) < 2:
        raise ValueError("Evaluation requires nonempty records with at least two tokens")
    print(f"{len(records)} records, {sum(lengths)} input tokens, "
          f"{len(set(lengths))} distinct lengths", file=sys.stderr, flush=True)

    model = load_model()
    print("Evaluating BF16 baseline", file=sys.stderr, flush=True)
    baseline = evaluate(model, records)

    quantized_runs = []
    for index, (group_size, quantize_embeddings) in enumerate(configurations):
        if index:
            model = load_model()
        embedding_dtype = "INT4" if quantize_embeddings else "BF16"
        print(f"Evaluating INT4 with group size {group_size} and {embedding_dtype} embeddings",
              file=sys.stderr, flush=True)
        replace_linear_layers(model, group_size, quantize_embeddings=quantize_embeddings)
        quantized = evaluate(model, records)
        quantized_runs.append({
            "group_size": group_size,
            "quantized_embeddings": quantize_embeddings,
            "int4": quantized,
            "forward_speedup": baseline["forward_seconds"] / quantized["forward_seconds"],
            "storage_compression": baseline["model_storage_bytes"] / quantized["model_storage_bytes"],
            "peak_cuda_compression": baseline["peak_cuda_allocated_bytes"] / quantized["peak_cuda_allocated_bytes"],
        })
        del model
        gc.collect()
        torch.cuda.empty_cache()

    print(json.dumps({"bf16": baseline, "runs": quantized_runs}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
