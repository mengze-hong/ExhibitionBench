# evaluation/

Core evaluation scripts for all three ExhibitionBench tasks.

`sota_eval.py` runs the current evaluation protocol. TES ranks 50 anonymous
exhibition candidates (`EX_001`--`EX_050`) and returns the top 10. The earlier
object-set TES harness has been removed because it implements a different,
obsolete task.

MEIP asks for one ID. The ten-way evaluator reports Hit@1. Older single-choice
runs filled the other nine ranks in prompt order, so their MRR depends on
candidate order. For ranked predictions, `meip_eval.py` reports the numbers
of gold items, valid first choices, and complete permutations separately.
MRR and Hits@k use only complete permutations. The [previous evaluator](https://github.com/mengze-hong/ExhibitionBench/blob/a2a5fe955fbae12270a7454776fada6e6af856c6/evaluation/sota_eval.py)
documents the earlier scoring rule. Archived results and the separate
ablation scripts retain their original conventions.

Use a new `--tag` with `sota_eval.py` when changing data, sample limits, or
prompts. For all 1,409 MEIP questions use `--max-samples 1409`.

## Files

| Script | Purpose |
|---|---|
| `sota_eval.py` | Canonical evaluator — runs MEIP / TES / ECD on any model via OpenAI-compatible API |
| `openllm_baseline.py` | Lightweight evaluator for open-weight models (Ollama, vLLM, Groq, Together AI) |
| `meip_eval.py` | Standalone MEIP metric computation (MRR, Hit@1) |
| `ecd_generator.py` | ECD sample generation utilities |

## Quick Start

### Proprietary models (GPT / Claude / Gemini)

```bash
# Set credentials (copy .env.example → .env first)
export LLM_API_BASE="https://api.openai.com"
export LLM_API_KEY="sk-..."

# Run all three tasks on up to 200 samples each
python evaluation/sota_eval.py --task all --model gpt-5.1 --max-samples 200 --tag example

# Run only MEIP with zero-shot + CoT
python evaluation/sota_eval.py --task meip --model gpt-5.1 --cot --tag example_cot
```

### Open-weight models (Ollama / vLLM / Groq / Together AI)

```bash
# Local Ollama
python evaluation/openllm_baseline.py \
    --api-base http://localhost:11434/v1 \
    --api-key ollama \
    --model llama3:70b \
    --tasks meip tes ecd

# Groq (free tier)
python evaluation/openllm_baseline.py \
    --api-base https://api.groq.com/openai/v1 \
    --api-key $GROQ_API_KEY \
    --model llama-3.3-70b-versatile \
    --tasks meip tes ecd

# Together AI
python evaluation/openllm_baseline.py \
    --api-base https://api.together.xyz/v1 \
    --api-key $TOGETHER_API_KEY \
    --model meta-llama/Llama-3.1-8B-Instruct-Turbo \
    --tasks meip tes ecd
```

## Output

Each task writes `results/{task}_{model}_shot{n}.json`. A run tag adds a
suffix to both the result and the summary. For MEIP, `n_requested` counts
the selected questions and `n_samples` counts valid choices. `hit@1` is
the fraction of valid choices that match the gold ID.

## CLI Reference — sota_eval.py

```
--task       meip | tes | ecd | all
--model      model name (see MODELS dict) or 'all'
--max-samples  limit samples per task (default: 500)
--shot       few-shot examples: 0=zero-shot, 1, 3 (default: 0)
--cot        enable Chain-of-Thought prompting
--workers    concurrent threads (default: 100; reduce for rate-limited endpoints)
--force      re-run even if result file exists
--tag        append a run name to result filenames
--resume     resume MEIP from a partial raw_responses JSONL
--save-raw   save per-sample traces to results/raw_responses/
--summary    print aggregated table of existing results
```
