"""Greedy generation with MegaBake decode on one CUDA GPU.

The unmodified Hugging Face model runs over its own ``StaticCache`` under
``torch.compile(backend=megabake)``: MegaBake compiles the captured FX graph,
cache writes included. This simple example processes the prompt one token at
a time, so it exercises the same static KV cache as decoding; it is not an
optimized prefill path.
"""

from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from megabake import make_backend


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--prompt", default="Explain what a GPU does in one sentence.")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--raw-prompt", action="store_true", help="do not apply a chat template")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if not torch.cuda.is_available():
        parser.error("a CUDA GPU is required")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if args.raw_prompt:
        prompt_ids = tokenizer(args.prompt, return_tensors="pt").input_ids
    else:
        prompt_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).input_ids
    tokens = prompt_ids[0].tolist()
    if not tokens:
        parser.error("the prompt must contain at least one token")
    from transformers import StaticCache

    capacity = len(tokens) + args.max_new_tokens
    model = (
        AutoModelForCausalLM.from_pretrained(args.model, attn_implementation="sdpa", dtype=torch.bfloat16)
        .to("cuda")
        .eval()
    )
    model.config.use_cache = False
    cache = StaticCache(config=model.config, max_cache_len=capacity)
    backend = make_backend(mode="decode", compile_kernel=True, scheduler="phase")
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    eos_ids = model.generation_config.eos_token_id
    eos_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])

    def advance(token: int, position: int, forward=compiled) -> torch.Tensor:
        token_ids = torch.tensor([[token]], device="cuda", dtype=torch.long)
        position_ids = torch.tensor([[position]], device="cuda", dtype=torch.long)
        return forward(
            input_ids=token_ids,
            position_ids=position_ids,
            cache_position=position_ids.view(-1),
            past_key_values=cache,
            use_cache=True,
        ).logits

    # StaticCache allocates its tensors on first use: one eager step outside
    # the compiled graph (then the cache restarts from slot 0).
    with torch.no_grad():
        advance(tokens[0], 0, forward=model)
    cache.reset()

    with torch.no_grad():
        for position, token in enumerate(tokens):
            logits = advance(token, position)
        generated = []
        for _ in range(args.max_new_tokens):
            token = int(logits[0, -1].argmax().item())
            if token in eos_ids:
                break
            generated.append(token)
            if len(generated) < args.max_new_tokens:
                logits = advance(token, len(tokens) + len(generated) - 1)
    print(tokenizer.decode(generated, skip_special_tokens=True))


if __name__ == "__main__":
    main()
