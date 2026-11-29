"""Test models in plain PyTorch: no MegaBake op appears in any of them.

Decode fixtures keep a static KV cache the way Hugging Face's ``StaticCache``
does: ``[batch, kv_heads, capacity, head_dim]`` tensors the step writes its
new key and value into with ``index_copy_`` at ``cache_position``, then
``scaled_dot_product_attention`` over the slots up to it."""

from __future__ import annotations

import torch


class CompleteMLP(torch.nn.Module):
    def __init__(
        self,
        hidden_size: int = 576,
        intermediate_size: int = 1536,
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.gate_weight = torch.nn.Parameter(
            torch.randn(intermediate_size, hidden_size, device=device, dtype=dtype)
        )
        self.up_weight = torch.nn.Parameter(
            torch.randn(intermediate_size, hidden_size, device=device, dtype=dtype)
        )
        self.down_weight = torch.nn.Parameter(
            torch.randn(hidden_size, intermediate_size, device=device, dtype=dtype)
        )

    def forward(self, source: torch.Tensor):
        gate = torch.nn.functional.linear(source, self.gate_weight)
        up = torch.nn.functional.linear(source, self.up_weight)
        activated = torch.nn.functional.silu(gate)
        fused = activated * up
        output = torch.nn.functional.linear(fused, self.down_weight)
        return output, gate, activated, fused


def rms_norm(source, weight, residual):
    widened = source.float()
    variance = torch.pow(widened, 2).mean(dim=-1, keepdim=True)
    normalized = torch.rsqrt(variance + 1e-5) * widened
    return (normalized * weight).to(torch.bfloat16) + residual


def rotate_half(source, cosine, sine):
    half = source.shape[-1] // 2
    first = source[..., :half] * cosine[..., :half] - source[..., half:] * sine[..., :half]
    second = source[..., half:] * cosine[..., :half] + source[..., :half] * sine[..., :half]
    return torch.cat((first, second), dim=-1)


def grouped_attention(query, key, value, mask):
    query = query.permute(0, 2, 1, 3)
    grouped_key = key.permute(0, 2, 1, 3).repeat_interleave(query.shape[1] // key.shape[2], dim=1)
    grouped_value = value.permute(0, 2, 1, 3).repeat_interleave(
        query.shape[1] // value.shape[2], dim=1
    )
    scores = (query @ grouped_key.transpose(-2, -1)) * query.shape[-1] ** -0.5 + mask
    probabilities = torch.softmax(scores.float(), dim=-1).to(query.dtype)
    return probabilities @ grouped_value


class TransformerBlock(torch.nn.Module):
    def __init__(
        self,
        hidden_size: int = 16,
        heads: int = 2,
        key_value_heads: int = 1,
        intermediate_size: int = 32,
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        if hidden_size % heads or heads % key_value_heads:
            raise ValueError("TransformerBlock requires divisible head counts")
        self.heads = heads
        self.key_value_heads = key_value_heads
        self.head_dim = hidden_size // heads
        self.input_norm_weight = torch.nn.Parameter(
            torch.randn(hidden_size, device=device, dtype=dtype)
        )
        self.query_weight = torch.nn.Parameter(
            torch.randn(hidden_size, hidden_size, device=device, dtype=dtype) / hidden_size**0.5
        )
        self.key_weight = torch.nn.Parameter(
            torch.randn(
                key_value_heads * self.head_dim,
                hidden_size,
                device=device,
                dtype=dtype,
            )
            / hidden_size**0.5
        )
        self.value_weight = torch.nn.Parameter(
            torch.randn(
                key_value_heads * self.head_dim,
                hidden_size,
                device=device,
                dtype=dtype,
            )
            / hidden_size**0.5
        )
        self.output_weight = torch.nn.Parameter(
            torch.randn(hidden_size, hidden_size, device=device, dtype=dtype) / hidden_size**0.5
        )
        self.post_norm_weight = torch.nn.Parameter(
            torch.randn(hidden_size, device=device, dtype=dtype)
        )
        self.gate_weight = torch.nn.Parameter(
            torch.randn(intermediate_size, hidden_size, device=device, dtype=dtype)
            / hidden_size**0.5
        )
        self.up_weight = torch.nn.Parameter(
            torch.randn(intermediate_size, hidden_size, device=device, dtype=dtype)
            / hidden_size**0.5
        )
        self.down_weight = torch.nn.Parameter(
            torch.randn(hidden_size, intermediate_size, device=device, dtype=dtype)
            / intermediate_size**0.5
        )

    def _attention(
        self,
        source,
        query_cosine,
        query_sine,
        key_cosine,
        key_sine,
        mask,
    ):
        batch, sequence, _ = source.shape
        query = torch.nn.functional.linear(source, self.query_weight).view(
            batch, sequence, self.heads, self.head_dim
        )
        key = torch.nn.functional.linear(source, self.key_weight).view(
            batch, sequence, self.key_value_heads, self.head_dim
        )
        query = rotate_half(query, query_cosine, query_sine)
        key = rotate_half(key, key_cosine, key_sine)
        value = torch.nn.functional.linear(source, self.value_weight).view(
            batch, sequence, self.key_value_heads, self.head_dim
        )
        attention = grouped_attention(query, key, value, mask)
        return attention.permute(0, 2, 1, 3).reshape(batch, sequence, -1)

    def _mlp(self, source):
        gate = torch.nn.functional.linear(source, self.gate_weight)
        up = torch.nn.functional.linear(source, self.up_weight)
        activated = torch.nn.functional.silu(gate)
        fused = activated * up
        return torch.nn.functional.linear(fused, self.down_weight), gate, activated, fused

    def forward(
        self,
        source,
        residual,
        query_cosine,
        query_sine,
        key_cosine,
        key_sine,
        mask,
    ):
        normalized = rms_norm(source, self.input_norm_weight, residual)
        projected = torch.nn.functional.linear(
            self._attention(
                normalized,
                query_cosine,
                query_sine,
                key_cosine,
                key_sine,
                mask,
            ),
            self.output_weight,
        )
        attention_hidden = projected + source
        normalized_hidden = rms_norm(attention_hidden, self.post_norm_weight, attention_hidden)
        mlp_output, gate, activated, fused = self._mlp(normalized_hidden)
        return mlp_output + attention_hidden, gate, activated, fused


def repeat_kv(states: torch.Tensor, groups: int) -> torch.Tensor:
    """``[B, KVH, S, D]`` as ``[B, KVH * groups, S, D]`` through views, as
    Hugging Face expands grouped keys and values."""
    if groups == 1:
        return states
    batch, heads, length, dim = states.shape
    return states[:, :, None].expand(batch, heads, groups, length, dim).reshape(
        batch, heads * groups, length, dim
    )


def cached_attention(query, key_cache, value_cache, cache_position):
    """SDPA of ``[B, H, 1, D]`` queries over slots ``0 .. cache_position`` of
    ``[B, KVH, capacity, D]`` caches: one decode step over a static cache."""
    capacity = key_cache.shape[2]
    visible = (torch.arange(capacity, device=query.device) <= cache_position).view(
        1, 1, 1, capacity
    )
    groups = query.shape[1] // key_cache.shape[1]
    return torch.nn.functional.scaled_dot_product_attention(
        query,
        repeat_kv(key_cache, groups),
        repeat_kv(value_cache, groups),
        attn_mask=visible,
    )


def write_cache(cache, cache_position, states):
    """Store ``[B, S, KVH, D]`` states at slots ``cache_position`` of a
    ``[B, KVH, capacity, D]`` cache, in place (StaticCache's ``index_copy_``)."""
    cache.index_copy_(2, cache_position, states.transpose(1, 2))


class CachedDecodeAttention(torch.nn.Module):
    """One decode step of attention over a static KV cache: the new key and
    value (``[B, KVH, 1, D]``) go to slot ``cache_position`` of the
    ``[B, KVH, capacity, D]`` caches in place, then ``[B, H, 1, D]`` queries
    attend over the slots up to it."""

    def forward(self, query, key, value, key_cache, value_cache, cache_position):
        key_cache.index_copy_(2, cache_position, key)
        value_cache.index_copy_(2, cache_position, value)
        return cached_attention(query, key_cache, value_cache, cache_position)


def cached_decode_inputs(
    batch: int = 1,
    heads: int = 4,
    kv_heads: int = 2,
    head_dim: int = 64,
    capacity: int = 8,
    position: int = 3,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
):
    """Inputs of ``CachedDecodeAttention``: random query, key, value and caches."""
    return (
        torch.randn(batch, heads, 1, head_dim, device=device, dtype=dtype),
        torch.randn(batch, kv_heads, 1, head_dim, device=device, dtype=dtype),
        torch.randn(batch, kv_heads, 1, head_dim, device=device, dtype=dtype),
        torch.randn(batch, kv_heads, capacity, head_dim, device=device, dtype=dtype),
        torch.randn(batch, kv_heads, capacity, head_dim, device=device, dtype=dtype),
        torch.tensor([position], device=device),
    )


class StatefulTransformerBlock(TransformerBlock):
    """One decode step of ``TransformerBlock`` over a static KV cache."""

    def forward(
        self,
        source,
        residual,
        query_cosine,
        query_sine,
        key_cosine,
        key_sine,
        key_cache,
        value_cache,
        cache_position,
    ):
        batch = source.shape[0]
        normalized = rms_norm(source, self.input_norm_weight, residual)
        query = torch.nn.functional.linear(normalized, self.query_weight).view(
            batch, 1, self.heads, self.head_dim
        )
        key = torch.nn.functional.linear(normalized, self.key_weight).view(
            batch, 1, self.key_value_heads, self.head_dim
        )
        query = rotate_half(query, query_cosine, query_sine)
        key = rotate_half(key, key_cosine, key_sine)
        value = torch.nn.functional.linear(normalized, self.value_weight).view(
            batch, 1, self.key_value_heads, self.head_dim
        )
        write_cache(key_cache, cache_position, key)
        write_cache(value_cache, cache_position, value)
        attention = cached_attention(query.transpose(1, 2), key_cache, value_cache, cache_position)
        attention_flat = attention.transpose(1, 2).reshape(batch, 1, -1)
        projected = torch.nn.functional.linear(attention_flat, self.output_weight)
        attention_hidden = projected + source
        normalized_hidden = rms_norm(attention_hidden, self.post_norm_weight, attention_hidden)
        mlp_output, gate, activated, fused = self._mlp(normalized_hidden)
        return mlp_output + attention_hidden, gate, activated, fused


SMOLLM_MODEL_NAME = "HuggingFaceTB/SmolLM-135M"
SMOLLM_REVISION = "1d461723eec654e65efdc40cf49301c89c0c92f4"


class StatefulSmolLM(torch.nn.Module):
    """SmolLM decode over static KV caches: ``forward(input_ids,
    position_ids, *key_caches, *value_caches)`` writes each layer's new key
    and value at ``position_ids`` and attends over the slots up to it."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model.model
        self.lm_head = model.lm_head
        self.query_heads = model.config.num_attention_heads
        self.key_value_heads = model.config.num_key_value_heads
        self.head_dim = model.config.hidden_size // self.query_heads

    def cache_shape(self, capacity: int, batch: int = 1) -> tuple[int, int, int, int]:
        return (batch, self.key_value_heads, capacity, self.head_dim)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        *caches: torch.Tensor,
    ):
        layer_count = len(self.model.layers)
        key_caches = caches[:layer_count]
        value_caches = caches[layer_count : 2 * layer_count]
        hidden = self.model.embed_tokens(input_ids)
        position_ids = position_ids.to(torch.int64)
        cache_position = position_ids.view(-1)
        for layer, key_cache, value_cache in zip(
            self.model.layers,
            key_caches,
            value_caches,
            strict=True,
        ):
            residual = hidden
            normalized = layer.input_layernorm(hidden)
            attention = layer.self_attn
            batch, sequence, _ = normalized.shape
            query = torch.nn.functional.linear(normalized, attention.q_proj.weight).view(
                batch, sequence, self.query_heads, self.head_dim
            )
            key = torch.nn.functional.linear(normalized, attention.k_proj.weight).view(
                batch, sequence, self.key_value_heads, self.head_dim
            )
            value = torch.nn.functional.linear(normalized, attention.v_proj.weight).view(
                batch, sequence, self.key_value_heads, self.head_dim
            )
            cosine, sine = self.model.rotary_emb(normalized, position_ids)
            query_cosine = cosine[:, :, None, :].expand(
                batch, sequence, self.query_heads, self.head_dim
            )
            query_sine = sine[:, :, None, :].expand(
                batch, sequence, self.query_heads, self.head_dim
            )
            key_cosine = cosine[:, :, None, :].expand(
                batch, sequence, self.key_value_heads, self.head_dim
            )
            key_sine = sine[:, :, None, :].expand(
                batch, sequence, self.key_value_heads, self.head_dim
            )
            query = rotate_half(query, query_cosine, query_sine)
            key = rotate_half(key, key_cosine, key_sine)
            write_cache(key_cache, cache_position, key)
            write_cache(value_cache, cache_position, value)
            attended = cached_attention(
                query.transpose(1, 2), key_cache, value_cache, cache_position
            )
            projected = torch.nn.functional.linear(
                attended.transpose(1, 2).reshape(batch, sequence, -1), attention.o_proj.weight
            )
            hidden = residual + projected
            residual = hidden
            normalized = layer.post_attention_layernorm(hidden)
            gate = torch.nn.functional.linear(normalized, layer.mlp.gate_proj.weight)
            up = torch.nn.functional.linear(normalized, layer.mlp.up_proj.weight)
            fused = torch.nn.functional.silu(gate) * up
            hidden = residual + torch.nn.functional.linear(fused, layer.mlp.down_proj.weight)
        logits = self.lm_head(self.model.norm(hidden))
        return logits


def SmolLMArchitecture(
    layers: int = 30,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> torch.nn.Module:
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        hidden_size=576,
        intermediate_size=1536,
        num_attention_heads=9,
        num_key_value_heads=3,
        num_hidden_layers=layers,
        vocab_size=49152,
        max_position_embeddings=4,
    )
    with torch.device(device):
        model = LlamaForCausalLM(config)
    model.set_attn_implementation("eager")
    model.config.use_cache = False
    return model.to(dtype=dtype).eval()


def StatefulSmolLMArchitecture(
    layers: int = 30,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> StatefulSmolLM:
    return StatefulSmolLM(SmolLMArchitecture(layers=layers, device=device, dtype=dtype)).eval()
