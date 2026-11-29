import torch
import triton
import triton.language as tl
from torch import nn


@triton.autotune(
    configs=[triton.Config({}, num_warps=w) for w in (1, 2, 4)],
    key=["N", "K", "GROUP"],
    cache_results=True,
)
@triton.jit
def _pack_kernel(weight, packed, scales, N: tl.constexpr, K: tl.constexpr, GROUP: tl.constexpr):
    row = tl.program_id(0)
    group = tl.program_id(1)
    cols = group * GROUP + tl.arange(0, GROUP)
    w = tl.load(weight + row * K + cols, cols < K, 0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(w), 0) / 7, 2.0 ** -24).to(tl.float16)
    magnitude = tl.minimum(tl.floor(tl.abs(w) / scale.to(tl.float32) + 0.5), 7)
    codes = tl.where(w < 0, -magnitude, magnitude).to(tl.int32) & 15
    low, high = tl.split(tl.reshape(codes, (GROUP // 2, 2)))
    pair = group * (GROUP // 2) + tl.arange(0, GROUP // 2)
    tl.store(packed + row * tl.cdiv(K, 2) + pair, low | (high << 4), pair < tl.cdiv(K, 2))
    tl.store(scales + row * tl.cdiv(K, GROUP) + group, scale)


@triton.autotune(
    configs=[triton.Config({"BLOCK": block}, num_warps=warps, num_stages=1)
             for block in (32, 64) for warps in (4, 8)],
    key=["M", "N", "K", "GROUP"],
    cache_results=True,
)
@triton.jit
def _matmul_kernel(x, packed, scales, out, M, N: tl.constexpr, K: tl.constexpr, GROUP: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    offset = tl.arange(0, GROUP)
    acc = tl.full((BLOCK, BLOCK), 0.0, tl.float32)
    for group in range(tl.cdiv(K, GROUP)):
        k = group * GROUP + offset
        a = tl.load(x + row[:, None] * K + k[None, :], (row[:, None] < M) & (k[None, :] < K), 0)
        byte = tl.load(packed + col[:, None] * tl.cdiv(K, 2) + k[None, :] // 2, (col[:, None] < N) & (k[None, :] < K), 0).to(tl.int32)
        nibble = (byte >> (4 * (offset[None, :] % 2))) & 15
        signed = tl.where(nibble < 8, nibble, nibble - 16)
        scale = tl.load(scales + col * tl.cdiv(K, GROUP) + group, col < N, 0)
        w = (signed * scale[:, None].to(tl.float32)).to(a.dtype)
        acc = tl.dot(a, tl.trans(w), acc)
    tl.store(out + row[:, None] * N + col[None, :], acc, (row[:, None] < M) & (col[None, :] < N))


def pack_weights(weight: torch.Tensor, group_size: int = 128):
    n, k = weight.shape
    groups = triton.cdiv(k, group_size)
    packed = weight.new_empty((n, triton.cdiv(k, 2)), dtype=torch.int8)
    scales = weight.new_empty((n, groups), dtype=torch.float16)
    _pack_kernel[(n, groups)](weight.contiguous(), packed, scales, n, k, group_size)
    return packed, scales


def matmul_int4(x, packed, scales, group_size: int = 128, *, out=None):
    m, k = x.shape
    n = packed.shape[0]
    if out is None:
        out = x.new_empty((m, n))
    if m == 0:
        return out

    def grid(meta):
        block = meta["BLOCK"]
        return triton.cdiv(m, block), triton.cdiv(n, block)

    _matmul_kernel[grid](x.contiguous(), packed, scales, out, m, n, k, group_size)
    return out


@triton.jit
def _embedding_kernel(ids, packed, scales, out, N: tl.constexpr, K: tl.constexpr,
                      GROUP: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(ids + row).to(tl.int64)
    valid = (token >= 0) & (token < N) & (cols < K)
    byte = tl.load(packed + token * tl.cdiv(K, 2) + cols // 2, valid, 0).to(tl.int32)
    nibble = (byte >> (4 * (cols % 2))) & 15
    signed = tl.where(nibble < 8, nibble, nibble - 16)
    scale = tl.load(scales + token * tl.cdiv(K, GROUP) + cols // GROUP, valid, 0)
    tl.store(out + row * K + cols, signed * scale.to(tl.float32), cols < K)


class Int4Embedding(nn.Module):
    def __init__(self, embedding: nn.Embedding, group_size: int, packed_weights=None):
        super().__init__()
        self.num_embeddings = embedding.num_embeddings
        self.embedding_dim = embedding.embedding_dim
        self.dtype = embedding.weight.dtype
        self.group_size = group_size
        if packed_weights is None:
            packed_weights = pack_weights(embedding.weight.detach().to(torch.float16), group_size)
        packed, scales = packed_weights
        self.register_buffer("packed", packed)
        self.register_buffer("scales", scales)

    def forward(self, ids):
        out = ids.new_empty((*ids.shape, self.embedding_dim), dtype=self.dtype)
        if ids.numel():
            block = 256
            grid = (ids.numel(), triton.cdiv(self.embedding_dim, block))
            _embedding_kernel[grid](ids.contiguous(), self.packed, self.scales, out,
                                    self.num_embeddings, self.embedding_dim, self.group_size, block)
        return out


class Int4Linear(nn.Module):
    def __init__(self, linear: nn.Linear, group_size: int):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.group_size = group_size
        packed, scales = pack_weights(linear.weight.detach().to(torch.float16), group_size)
        self.register_buffer("packed", packed)
        self.register_buffer("scales", scales)
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach())

    def forward(self, x):
        y = matmul_int4(x.reshape(-1, self.in_features), self.packed, self.scales,
                        self.group_size)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*x.shape[:-1], self.out_features)


def replace_linear_layers(model: nn.Module, group_size: int = 128, *, quantize_embeddings: bool = False):
    embedding = model.get_input_embeddings() if quantize_embeddings else None
    head = model.get_output_embeddings() if embedding is not None else None
    layers = [(name, layer) for name, layer in model.named_modules()
              if name and isinstance(layer, nn.Linear)]
    shared = None
    for name, layer in layers:
        quantized = Int4Linear(layer, group_size)
        model.set_submodule(name, quantized)
        if layer is head and layer.weight is embedding.weight:
            shared = quantized.packed, quantized.scales
    if embedding is not None:
        model.set_input_embeddings(Int4Embedding(embedding, group_size, shared))
    return len(layers)
