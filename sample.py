import argparse
import json
import os
from pathlib import Path

import torch

from tokenizer import TiktokenTokenizer
from checkpoint_compat import check_config, config_kwargs, load_weights
from model import TransformerConfig, GPT


def get_args():
    p = argparse.ArgumentParser()
    # Model config (used for auto-generating model-name if not provided)

    p.add_argument("--out-dir", type=str, default=os.environ.get("OUTPUT_DIR", "checkpoints"), help="Output directory containing latest.pt")
    p.add_argument("--model-name", type=str, required=True, help="Name of the model run")
    p.add_argument("--prompt", type=str, default="Hello")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=0)
    return p.parse_args()


def generate_text(model_name: str, prompts: list[str], out_dir: str = None, max_new_tokens: int = 200, temperature: float = 1.0, top_k: int = 0):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if out_dir is None:
        out_dir = os.environ.get("OUTPUT_DIR", "checkpoints")
    ckpt_path = Path(out_dir) / model_name / "latest.pt"

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")

    print(f"Loading checkpoint from {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg_dict = ckpt.get("config")
    if cfg_dict is None:
        raise ValueError("Checkpoint missing config")

    unknown = check_config(cfg_dict, source=str(ckpt_path))
    cfg = TransformerConfig(**config_kwargs(cfg_dict))
    print("Loaded model config:")
    print(json.dumps(cfg_dict, indent=2))
    model = GPT(cfg).to(device)
    load_weights(model, ckpt["model"], unknown, source=str(ckpt_path))
    model.eval()

    tokenizer = TiktokenTokenizer(name="gpt2")

    results = []
    for prompt in prompts:
        x = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
        y = model.generate(x, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)
        out = tokenizer.decode(y[0].tolist())
        results.append(out)
        
    return results

def main():
    args = get_args()
    results = generate_text(
        model_name=args.model_name,
        prompts=[args.prompt],
        out_dir=args.out_dir,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k
    )
    for res in results:
        print(res)


if __name__ == "__main__":
    main()
