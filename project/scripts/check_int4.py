import torch

from src.int4 import Int4Embedding, Int4Linear, matmul_int4, pack_weights


def dequantize(packed, scales, k, group_size):
    packed = packed.int()
    codes = torch.stack((packed & 15, (packed >> 4) & 15), dim=-1).flatten(1)[:, :k]
    signed = torch.where(codes < 8, codes, codes - 16)
    columns = torch.arange(k, device=packed.device)
    return signed.float() * scales[:, columns // group_size].float()


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    device = "cuda"
    values = torch.tensor([[-7, -1, 0, 7, 3]], dtype=torch.float16, device=device)
    packed, scales = pack_weights(values)
    assert packed.flatten().tolist() == [-7, 112, 3]
    torch.testing.assert_close(matmul_int4(values, packed, scales), values @ values.T)

    n, k = 73, 281
    weight = torch.randn((n, k), device=device, dtype=torch.float16)
    weight[0].zero_()
    x = torch.randn((k, 37), device=device, dtype=torch.bfloat16).T
    out = x.new_empty((x.size(0), n))
    columns = torch.arange(k, device=device)
    for group_size in (32, 64, 128, 256):
        packed, scales = pack_weights(weight, group_size)
        reconstructed = dequantize(packed, scales, k, group_size)
        max_rounding_error = 0.502 * scales[:, columns // group_size]
        assert torch.all((reconstructed - weight.float()).abs() <= max_rounding_error)
        expected = x @ reconstructed.to(x.dtype).T
        matmul_int4(x, packed, scales, group_size, out=out)
        torch.testing.assert_close(out, expected, rtol=0.01, atol=0.02)

    linear = torch.nn.Linear(k, n, device=device, dtype=torch.bfloat16)
    layer = Int4Linear(linear, 128)
    x = torch.randn((2, 19, k), device=device, dtype=torch.bfloat16)
    dense_weight = dequantize(layer.packed, layer.scales, k, 128).to(x.dtype)
    torch.testing.assert_close(layer(x), x @ dense_weight.T + layer.bias, rtol=0.01, atol=0.03)
    ids = torch.tensor([[n - 1, 0, 7], [7, 3, 5]], device=device).T
    embedding = torch.nn.Embedding(n, k, device=device, dtype=torch.bfloat16)
    lookup = Int4Embedding(embedding, 128)
    dense = dequantize(lookup.packed, lookup.scales, k, 128).to(embedding.weight.dtype)
    torch.testing.assert_close(lookup(ids), dense[ids], rtol=0, atol=0)
    print("ok")


if __name__ == "__main__":
    main()
