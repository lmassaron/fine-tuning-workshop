# Workshop Tools

## `lora_rank_estimator.py`

Estimates:
1. **Model perplexity** ($\text{PPL}$) and **Shannon surprise** ($\log_2(\text{PPL})$ bits/token) of a Hugging Face causal LM on a Hugging Face dataset.
2. **Minimum & recommended LoRA rank ($r$)** using the information-theoretic capacity bound from Thinking Machines Lab's [*LoRA Without Regret*](https://thinkingmachines.ai/blog/lora/) and Allen-Zhu & Li (2024):

$$I_{\text{dataset}} = N_{\text{tokens}} \cdot \log_2(\text{PPL}), \qquad C_{\text{LoRA}}(r) = 2 \cdot r \sum_{W \in \mathcal{L}} (d_{\text{in}}^{(W)} + d_{\text{out}}^{(W)})$$

$$r_{\min} = \left\lceil \frac{I_{\text{dataset}}}{2 \sum_{W \in \mathcal{L}} (d_{\text{in}}^{(W)} + d_{\text{out}}^{(W)})} \right\rceil$$

By default, it targets **`all-linear`** layers (attention + MLP), following *LoRA Without Regret*, and also prints an **attention-only** comparison and an **RL (~1 bit/episode)** reference.

### Usage

Activate any workshop environment that has `torch`, `transformers`, `datasets`, and `tqdm` (e.g., `reasoned-financial-sentiment/.venv`), then run:

```bash
python tools/lora_rank_estimator.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --dataset lmassaron/FinancialPhraseBank_explained \
  --text-column sentence,explanation \
  --max-samples 200
```

### Key Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--model` | *(required)* | Hugging Face causal LM ID |
| `--dataset` | *(required)* | Hugging Face dataset ID |
| `--dataset-config` | `None` | Optional dataset subset/config |
| `--split` | `train` | Dataset split |
| `--text-column` | auto | Comma-separated column(s) to evaluate (supports plain text and chat message lists) |
| `--max-samples` | `200` | Rows scored for perplexity (`0` = full split) |
| `--max-length` / `--stride` | `512` / `256` | Sliding window for long documents |
| `--target-modules` | `all-linear` | `all-linear`, `attention`, or comma-separated layer suffixes |
| `--bits-per-param` | `2.0` | Capacity in bits per LoRA parameter |
| `--safety-factor` | `1.0` | Optional capacity headroom multiplier (e.g. `2.0`) |
| `--load-in-4bit` | `False` | Load model in 4-bit NF4 (CUDA GPUs) |
| `--json-out` | `None` | Save full report to a JSON file |
