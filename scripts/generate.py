import argparse
from pathlib import Path

import torch
from rix.core import configure_runtime, load_model
from transformers import TextStreamer


def main():
    p = argparse.ArgumentParser(description="Stream text from a local Rix model folder")
    p.add_argument("prompt")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--chat", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--tokens", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.8, help="0 for greedy generation")
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--repetition-penalty", type=float, default=1.1)
    args = p.parse_args()
    if args.tokens < 1 or args.temperature < 0 or args.top_k < 0 or not 0 < args.top_p <= 1:
        p.error("Invalid generation parameters")
    device = "cpu" if args.cpu else configure_runtime()
    model, tok = load_model(args.model, device)
    if args.chat:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": args.prompt}], add_generation_prompt=True
        )
    else:
        ids = [tok.bos_token_id] + tok.encode(args.prompt, add_special_tokens=False)
    room = model.config.max_position_embeddings - len(ids)
    if room < 1:
        p.error("Prompt fills the entire context. Shorten it.")
    inputs = torch.tensor([ids], device=device)
    options = {"do_sample": False}
    if args.temperature:
        options.update(do_sample=True, top_p=args.top_p, top_k=args.top_k, temperature=args.temperature)
    with torch.inference_mode():
        model.generate(
            inputs,
            attention_mask=torch.ones_like(inputs),
            max_new_tokens=min(room, args.tokens),
            use_cache=True,
            repetition_penalty=args.repetition_penalty,
            suppress_tokens=list(range(len(tok), model.config.vocab_size)) or None,
            streamer=TextStreamer(tok, skip_prompt=True, skip_special_tokens=True),
            **options,
        )


if __name__ == "__main__":
    main()
