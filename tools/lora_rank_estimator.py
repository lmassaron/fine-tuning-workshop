#!/usr/bin/env python3
"""
LoRA Rank & Dataset Perplexity Estimator
========================================

Based on "LoRA Without Regret" (Thinking Machines Lab, https://thinkingmachines.ai/blog/lora/)
and Allen-Zhu & Li (2024, "Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws").

Given a Hugging Face causal LM and a Hugging Face dataset, this script:
  1. Estimates the model's perplexity (and bits/token Shannon surprise) on the dataset.
  2. Estimates the total bits of new information in the dataset relative to the base model.
  3. Inspects the model's linear layers to compute exact LoRA parameters per unit rank,
     then estimates the minimum and recommended LoRA rank assuming ~2 bits/parameter capacity.

Usage:
  python tools/lora_rank_estimator.py \
      --model Qwen/Qwen2.5-1.5B-Instruct \
      --dataset lmassaron/FinancialPhraseBank_explained \
      --text-column sentence,explanation \
      --max-samples 200
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
from datasets import load_dataset
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ATTENTION_SUFFIXES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "qkv_proj",
    "c_attn",
    "c_proj",
    "query",
    "key",
    "value",
    "out_proj",
)

# Layers that should never receive LoRA in standard causal LM adapters
EXCLUDED_LINEAR_NAMES = ("lm_head", "embed_tokens", "wte", "wpe", "score", "classifier")


def detect_device() -> tuple[torch.device, torch.dtype]:
    """Selects optimal device and compute dtype (CUDA > MPS > CPU)."""
    if torch.cuda.is_available():
        bf16_ok = torch.cuda.get_device_capability()[0] >= 8
        return torch.device("cuda"), (torch.bfloat16 if bf16_ok else torch.float16)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        try:
            torch.zeros(1, device="mps", dtype=torch.bfloat16)
            return torch.device("mps"), torch.bfloat16
        except (RuntimeError, TypeError):
            return torch.device("mps"), torch.float16
    return torch.device("cpu"), torch.float32


def is_linear_layer(module: nn.Module) -> bool:
    """Detects standard nn.Linear as well as bitsandbytes 4-bit/8-bit linear layers."""
    if isinstance(module, nn.Linear):
        return True
    cls_name = type(module).__name__
    return cls_name in ("Linear4bit", "Linear8bitLt") and hasattr(module, "in_features") and hasattr(module, "out_features")


def count_lora_params_per_rank(
    model: nn.Module,
    target_mode: str = "all-linear",
) -> tuple[int, int, list[str]]:
    """
    Computes exact LoRA parameters added per unit rank (r=1):
        sum_{(in_f, out_f) in target_layers} (in_f + out_f)

    Returns:
        (params_per_rank, num_matched_layers, matched_suffixes)
    """
    custom_suffixes: tuple[str, ...] | None = None
    if target_mode == "attention":
        custom_suffixes = ATTENTION_SUFFIXES
    elif target_mode != "all-linear":
        custom_suffixes = tuple(s.strip() for s in target_mode.split(",") if s.strip())

    params_per_rank = 0
    matched_layers = 0
    matched_suffixes: set[str] = set()

    for name, module in model.named_modules():
        if not is_linear_layer(module):
            continue
        leaf = name.split(".")[-1]
        if leaf in EXCLUDED_LINEAR_NAMES or any(ex in name for ex in EXCLUDED_LINEAR_NAMES):
            continue
        if custom_suffixes is not None and leaf not in custom_suffixes:
            continue

        params_per_rank += int(module.in_features) + int(module.out_features)
        matched_layers += 1
        matched_suffixes.add(leaf)

    return params_per_rank, matched_layers, sorted(matched_suffixes)


def infer_text_columns(column_names: list[str], sample_row: dict) -> list[str]:
    """Auto-detects sensible text columns if the user did not specify --text-column."""
    preferred = [
        "text",
        "content",
        "sentence",
        "prompt",
        "instruction",
        "question",
        "input",
        "output",
        "response",
        "completion",
        "explanation",
        "answer",
        "messages",
        "conversations",
    ]
    found = [c for c in preferred if c in column_names]
    if found:
        return found
    # Fallback: all string columns
    return [c for c in column_names if isinstance(sample_row.get(c), str)]


def format_row_to_text(row: dict, columns: list[str], tokenizer) -> str:
    """Converts a dataset row into a plain string for tokenization."""
    parts: list[str] = []
    for col in columns:
        val = row.get(col)
        if val is None:
            continue
        if isinstance(val, str):
            val = val.strip()
            if val:
                parts.append(val)
        elif isinstance(val, list) and val and isinstance(val[0], dict):
            # Chat-style list of messages [{"role": ..., "content": ...}] or ShareGPT [{"from": ..., "value": ...}]
            normalized = []
            for turn in val:
                role = turn.get("role") or turn.get("from") or "user"
                content = turn.get("content") or turn.get("value") or ""
                if role == "human":
                    role = "user"
                elif role == "gpt":
                    role = "assistant"
                normalized.append({"role": role, "content": str(content)})
            if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
                try:
                    parts.append(tokenizer.apply_chat_template(normalized, tokenize=False))
                    continue
                except Exception:
                    pass
            parts.append("\n".join(f"{t['role']}: {t['content']}" for t in normalized))
        else:
            parts.append(str(val))
    return "\n\n".join(parts)


def compute_perplexity_and_bits(
    model: nn.Module,
    tokenizer,
    texts: Iterable[str],
    device: torch.device,
    max_length: int = 512,
    stride: int = 256,
) -> dict[str, float | int]:
    """
    Computes sliding-window negative log-likelihood, perplexity, and bits/token
    across a collection of texts.

    Sliding window ensures long documents are scored accurately without boundary
    artifacts, while short documents are scored in a single forward pass.
    """
    model.eval()
    total_nll_nats = 0.0
    total_scored_tokens = 0
    docs_evaluated = 0

    texts_list = list(texts)
    with torch.inference_mode():
        for text in tqdm(texts_list, desc="Evaluating perplexity"):
            if not text.strip():
                continue
            enc = tokenizer(text, return_tensors="pt", add_special_tokens=True)
            input_ids = enc["input_ids"][0]
            seq_len = input_ids.size(0)
            if seq_len < 2:
                continue

            docs_evaluated += 1
            prev_end_loc = 0

            for begin_loc in range(0, seq_len, stride):
                end_loc = min(begin_loc + max_length, seq_len)
                trg_len = end_loc - prev_end_loc
                chunk_ids = input_ids[begin_loc:end_loc].unsqueeze(0).to(device)
                target_ids = chunk_ids.clone()
                if trg_len < chunk_ids.size(1):
                    target_ids[:, :-trg_len] = -100

                # Number of valid next-token predictions in CausalLM shift:
                # Hugging Face shifts logits[:-1] against labels[1:]
                valid_targets = int((target_ids[:, 1:] != -100).sum().item())
                if valid_targets <= 0:
                    prev_end_loc = end_loc
                    if end_loc == seq_len:
                        break
                    continue

                outputs = model(input_ids=chunk_ids, labels=target_ids)
                loss_val = float(outputs.loss.item())
                if not math.isnan(loss_val) and not math.isinf(loss_val):
                    total_nll_nats += loss_val * valid_targets
                    total_scored_tokens += valid_targets

                prev_end_loc = end_loc
                if end_loc == seq_len:
                    break

    if total_scored_tokens == 0:
        raise ValueError("No valid tokens were scored. Check --text-column and dataset contents.")

    mean_nll_nats = total_nll_nats / total_scored_tokens
    perplexity = math.exp(min(mean_nll_nats, 50.0))  # guard against float overflow
    bits_per_token = mean_nll_nats / math.log(2.0)

    return {
        "docs_evaluated": docs_evaluated,
        "scored_tokens": total_scored_tokens,
        "mean_nll_nats": mean_nll_nats,
        "perplexity": perplexity,
        "bits_per_token": bits_per_token,
    }


def next_power_of_two(x: float) -> int:
    if x <= 1:
        return 1
    return 1 << math.ceil(math.log2(x))


def estimate_ranks(
    total_dataset_bits: float,
    params_per_rank: int,
    bits_per_param: float = 2.0,
    safety_factor: float = 1.0,
) -> dict[str, float | int]:
    """
    Calculates exact, ceiling, and power-of-2 recommended LoRA rank given:
        capacity_bits(r) = r * params_per_rank * bits_per_param >= total_dataset_bits * safety_factor
    """
    effective_bits = total_dataset_bits * safety_factor
    bits_per_rank = params_per_rank * bits_per_param
    exact_rank = effective_bits / bits_per_rank if bits_per_rank > 0 else float("inf")
    min_rank = max(1, math.ceil(exact_rank))
    rec_rank = next_power_of_two(exact_rank)

    return {
        "params_per_rank": params_per_rank,
        "bits_per_rank": bits_per_rank,
        "exact_rank": exact_rank,
        "min_rank": min_rank,
        "recommended_rank_pow2": rec_rank,
        "recommended_lora_params": rec_rank * params_per_rank,
        "recommended_capacity_bits": rec_rank * bits_per_rank,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate dataset perplexity and information-theoretic LoRA rank "
            "based on Thinking Machines' 'LoRA Without Regret' (2 bits/parameter)."
        )
    )
    parser.add_argument("--model", required=True, help="Hugging Face model ID (e.g. Qwen/Qwen2.5-1.5B-Instruct)")
    parser.add_argument("--dataset", required=True, help="Hugging Face dataset ID (e.g. lmassaron/FinancialPhraseBank_explained)")
    parser.add_argument("--dataset-config", default=None, help="Optional Hugging Face dataset config/subset name")
    parser.add_argument("--split", default="train", help="Dataset split to analyze (default: train)")
    parser.add_argument(
        "--text-column",
        default=None,
        help="Comma-separated column name(s) to concatenate (auto-detected if omitted)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=200,
        help="Number of rows to run through the model for perplexity estimation (0 = all rows, default: 200)",
    )
    parser.add_argument(
        "--max-total-samples",
        type=int,
        default=0,
        help="Optional cap on rows tokenized to estimate total dataset size (0 = entire split)",
    )
    parser.add_argument("--max-length", type=int, default=512, help="Sliding-window context length (default: 512)")
    parser.add_argument("--stride", type=int, default=256, help="Sliding-window stride (default: 256)")
    parser.add_argument(
        "--target-modules",
        default="all-linear",
        help="LoRA target modules: 'all-linear' (recommended by Thinking Machines), 'attention', or comma-separated names",
    )
    parser.add_argument(
        "--bits-per-param",
        type=float,
        default=2.0,
        help="Storage capacity in bits per LoRA parameter (default: 2.0, per Allen-Zhu & Li / Thinking Machines)",
    )
    parser.add_argument(
        "--safety-factor",
        type=float,
        default=1.0,
        help="Optional headroom multiplier on required bits (default: 1.0)",
    )
    parser.add_argument("--load-in-4bit", action="store_true", help="Load model in 4-bit NF4 (CUDA GPUs)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling (default: 42)")
    parser.add_argument("--json-out", default=None, help="Optional path to save results as JSON")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device, compute_dtype = detect_device()
    print(f"Device: {device} | Compute dtype: {compute_dtype}")

    # 1. Load dataset
    print(f"\nLoading dataset '{args.dataset}' (config={args.dataset_config}, split='{args.split}')...")
    ds = load_dataset(args.dataset, args.dataset_config, split=args.split)
    total_rows = len(ds)
    if total_rows == 0:
        print("Error: dataset split is empty.", file=sys.stderr)
        sys.exit(1)

    if args.text_column:
        text_cols = [c.strip() for c in args.text_column.split(",") if c.strip()]
        missing = [c for c in text_cols if c not in ds.column_names]
        if missing:
            print(f"Error: columns {missing} not found. Available: {ds.column_names}", file=sys.stderr)
            sys.exit(1)
    else:
        text_cols = infer_text_columns(ds.column_names, ds[0])
        if not text_cols:
            print(f"Error: could not infer text columns from {ds.column_names}. Pass --text-column.", file=sys.stderr)
            sys.exit(1)
    print(f"Dataset rows: {total_rows:,} | Text column(s): {text_cols}")

    # 2. Load tokenizer & model
    print(f"\nLoading tokenizer & model '{args.model}'...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict = {
        "dtype": compute_dtype,
        "trust_remote_code": True,
    }
    if args.load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model_kwargs["device_map"] = "auto"
    elif device.type in ("cuda", "mps"):
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    if "device_map" not in model_kwargs:
        model = model.to(device)
    model_device = next(model.parameters()).device

    total_base_params = sum(p.numel() for p in model.parameters())

    # 3. Inspect LoRA parameter budget per unit rank (both requested mode and attention-only reference)
    params_per_rank, num_layers, matched_suffixes = count_lora_params_per_rank(model, args.target_modules)
    attn_params_per_rank, attn_layers, _ = count_lora_params_per_rank(model, "attention")

    # 4. Tokenize dataset to get exact (or extrapolated) total token count
    count_rows = total_rows if args.max_total_samples <= 0 else min(args.max_total_samples, total_rows)
    count_ds = ds if count_rows == total_rows else ds.shuffle(seed=args.seed).select(range(count_rows))
    all_texts = [format_row_to_text(row, text_cols, tokenizer) for row in count_ds]

    # Fast batch tokenization on CPU to count total tokens
    tokenized_lengths = [
        len(ids)
        for ids in tokenizer(all_texts, add_special_tokens=True, truncation=False)["input_ids"]
    ]
    counted_tokens = sum(tokenized_lengths)
    avg_tokens_per_doc = counted_tokens / max(1, len(tokenized_lengths))
    estimated_total_tokens = int(round(avg_tokens_per_doc * total_rows))

    # 5. Select evaluation sample for perplexity
    if args.max_samples > 0 and args.max_samples < len(all_texts):
        rng = torch.Generator().manual_seed(args.seed)
        indices = torch.randperm(len(all_texts), generator=rng)[: args.max_samples].tolist()
        eval_texts = [all_texts[i] for i in indices]
    else:
        eval_texts = all_texts

    print(f"\nComputing perplexity on {len(eval_texts):,} documents (window={args.max_length}, stride={args.stride})...")
    ppl_stats = compute_perplexity_and_bits(
        model=model,
        tokenizer=tokenizer,
        texts=eval_texts,
        device=model_device,
        max_length=args.max_length,
        stride=args.stride,
    )

    # 6. Compute information content (bits) & LoRA rank estimates
    total_dataset_bits = estimated_total_tokens * ppl_stats["bits_per_token"]
    rank_est = estimate_ranks(
        total_dataset_bits=total_dataset_bits,
        params_per_rank=params_per_rank,
        bits_per_param=args.bits_per_param,
        safety_factor=args.safety_factor,
    )
    attn_rank_est = estimate_ranks(
        total_dataset_bits=total_dataset_bits,
        params_per_rank=attn_params_per_rank,
        bits_per_param=args.bits_per_param,
        safety_factor=args.safety_factor,
    )

    # RL reference: ~1 bit per episode (Thinking Machines blog)
    rl_total_bits = float(total_rows)
    rl_rank_est = estimate_ranks(
        total_dataset_bits=rl_total_bits,
        params_per_rank=params_per_rank,
        bits_per_param=args.bits_per_param,
        safety_factor=args.safety_factor,
    )

    # 7. Print clean report
    sep = "=" * 72
    print(f"\n{sep}")
    print("  LORA RANK & PERPLEXITY REPORT (Thinking Machines: LoRA Without Regret)")
    print(sep)
    print(f"Model                 : {args.model} ({total_base_params / 1e6:.1f}M params)")
    print(f"Dataset               : {args.dataset} [{args.split}] ({total_rows:,} rows)")
    print(f"Text column(s)        : {', '.join(text_cols)}")
    print(f"Avg tokens / example  : {avg_tokens_per_doc:.1f}")
    print(f"Total dataset tokens  : {estimated_total_tokens:,}")

    print("\n--- 1. Model Perplexity on Dataset ---")
    print(f"Evaluated docs/tokens : {ppl_stats['docs_evaluated']:,} docs / {ppl_stats['scored_tokens']:,} scored tokens")
    print(f"Mean NLL (nats/tok)   : {ppl_stats['mean_nll_nats']:.4f}")
    print(f"Perplexity (PPL)      : {ppl_stats['perplexity']:.2f}")
    print(f"Shannon surprise      : {ppl_stats['bits_per_token']:.4f} bits/token  (= log2(PPL))")
    print(f"Dataset info (SFT)    : {total_dataset_bits:,.0f} bits ({total_dataset_bits / 1e6:.2f} Mbits)")

    print(f"\n--- 2. LoRA Rank Estimation ({args.bits_per_param:.1f} bits/param, safety={args.safety_factor:.1f}x) ---")
    print(f"Target modules        : {args.target_modules} ({num_layers} layers: {', '.join(matched_suffixes)})")
    print(f"LoRA params per r=1   : {params_per_rank:,} params  ({rank_est['bits_per_rank'] / 1e6:.2f} Mbits/rank)")
    print(f"Exact required rank   : r = {rank_est['exact_rank']:.2f}")
    print(f"Minimum integer rank  : r = {rank_est['min_rank']}")
    print(
        f"Recommended rank (2^k): r = {rank_est['recommended_rank_pow2']}  "
        f"({rank_est['recommended_lora_params']:,} trainable params = "
        f"{100.0 * rank_est['recommended_lora_params'] / total_base_params:.2f}% of base, "
        f"capacity = {rank_est['recommended_capacity_bits'] / 1e6:.2f} Mbits)"
    )

    if args.target_modules == "all-linear" and attn_params_per_rank > 0:
        print(
            f"\nComparison (attention-only, {attn_layers} layers): "
            f"exact r = {attn_rank_est['exact_rank']:.2f} -> recommended r = {attn_rank_est['recommended_rank_pow2']}"
        )
        print("  Tip: 'LoRA Without Regret' recommends applying LoRA to ALL linear layers (attention + MLP).")

    print(
        f"\nRL reference (~1 bit/episode, {total_rows:,} episodes): "
        f"exact r = {rl_rank_est['exact_rank']:.4f} -> r = {rl_rank_est['recommended_rank_pow2']} is sufficient."
    )

    if rank_est["recommended_rank_pow2"] >= 256:
        print(
            "\nNote: Estimated SFT rank is high (>= 256). The dataset carries a large information load "
            "relative to this model; consider high-rank LoRA or full fine-tuning."
        )
    print(sep)

    if args.json_out:
        report = {
            "model": args.model,
            "total_base_params": total_base_params,
            "dataset": args.dataset,
            "dataset_config": args.dataset_config,
            "split": args.split,
            "text_columns": text_cols,
            "total_rows": total_rows,
            "avg_tokens_per_doc": avg_tokens_per_doc,
            "estimated_total_tokens": estimated_total_tokens,
            "perplexity_stats": ppl_stats,
            "total_dataset_bits_sft": total_dataset_bits,
            "bits_per_param": args.bits_per_param,
            "safety_factor": args.safety_factor,
            "target_modules": args.target_modules,
            "matched_layers": num_layers,
            "matched_suffixes": matched_suffixes,
            "sft_rank_estimate": rank_est,
            "attention_only_rank_estimate": attn_rank_est if attn_params_per_rank > 0 else None,
            "rl_rank_estimate": rl_rank_est,
        }
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2))
        print(f"Saved JSON report to {out_path}")


if __name__ == "__main__":
    main()
