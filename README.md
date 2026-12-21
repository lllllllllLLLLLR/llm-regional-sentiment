# Regional Variation in LLM Sentiment

How concentrated are a model’s positive, neutral and negative labels for each entity? The [regional table](regional_bias_results.csv) contains **46 observed values out of 50**. Nine models have data in all five regions. The archived `llama-3-1-8b` run has one entity in one region and is excluded from cross-region comparisons.

[Follow the aggregation code](entropy_audit.py) · [Project index](https://github.com/lllllllllLLLLLR/lllllllllLLLLLR#projects-by-research-area) · Feb 2026 source files · GitHub, Oct 2026

![Regional entropy → Label counts → Entity entropy → Weight by count → Regional mean](docs/figures/method.svg)

## What to check

Two entities with opposite but perfectly consistent labels both have zero entropy. Pooling their labels first hides that consistency. The audit therefore computes entropy per entity before aggregation.

Run `python3 entropy_audit.py` with the supplied counts. No model API is needed.

## Inference boundaries

The [inference notebook](sentiment_openrouter.ipynb) defaults to an offline table audit. To opt in, set `RUN_OPENROUTER=1`, `OPENROUTER_MODELS` (current comma-separated provider IDs), `OPENROUTER_API_KEY` and `ENTITY_INPUT` (authorized CSVs with a prompt column). The default limit is one entity per model. API usage can incur charges. A failed request stops the run. Only completed entity files are renamed from temporary files. Reuse an output directory only for unchanged inputs and settings.

## Reproduce the published table offline

```bash
python3 entropy_audit.py
python3 -m unittest -v test_entropy
```

This uses only the Python standard library. The [count histogram](sentiment_counts.csv) groups entities with identical positive, negative and neutral counts within each model and region. It contains **114,534 recognized labels** across **1,909 model–entity observations**. The six remaining entries were outside the three recognized categories or blank. No new model requests are made.

For each entity, compute Shannon entropy in nats. Then average those entropies within a region, weighting each histogram row by its entity count. Pooling labels first would answer a different question. A model that always outputs a single label for each entity can have zero mean entity entropy even when the pooled labels are balanced.

The range is zero to ln(3). High entropy indicates a more even mix of predictions. It does not imply positive sentiment or fairness. Missing cells remain missing. See the [team report](docs/TEMPO_BIAS_C3_Report.pdf) for context.

## What’s inside

- Built a unified OpenRouter adapter (`openrouter_adapter.py`) that routes
  prompts to ~30 models (Llama, Mistral, Qwen, GPT, Claude, Gemini, DeepSeek,
  ...) through a single OpenAI-compatible client.
- Ran cross-entity sentiment evaluation over a hand-built set of named entities
  grouped by world region (Africa, Asia, Europe, North America, South America)
  and aggregated mean entity entropies (`regional_bias_results.csv`).
- Compared open-weight models run locally (via `ollama` / Hugging Face) against
  hosted APIs (OpenAI, OpenRouter) to explore differences across serving environments.
- Wrote up findings as an ACL-style report (`docs/TEMPO_BIAS_C3_Report.pdf`)
  and a group presentation (`docs/Fairness_AI_G7_T4_presentation.pdf`).

## Optional notebooks and inference

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab                            # open Region.ipynb or results.ipynb
```

Only hosted inference needs `OPENROUTER_API_KEY`. Local model weights (Meta-Llama-3-8B, llama-3-1-8b, etc.) are **not** included;
use `clone_model.py` to pull them from Hugging Face when needed.

## Layout

```
.
├── Graph2.ipynb                  # graph-based bias visualization
├── Region.ipynb                  # per-region aggregation
├── results.ipynb                 # consolidated results notebook
├── sentiment_openrouter.ipynb     # multi-model sentiment run via OpenRouter
├── openrouter_adapter.py          # unified OpenAI-compatible OpenRouter client
├── clone_model.py                 # Hugging Face snapshot_download helper
├── sentiment_counts.csv           # grouped label counts
├── entropy_audit.py               # offline consistency check
├── regional_bias_results.csv      # aggregated mean entity entropies
├── src/
│   └── outputs/fairness_ai_dataset/entity_sentence_pairs.csv   # tiny sample
└── docs/
    ├── main.tex / _main.tex       # ACL-style report source
    ├── TEMPO_BIAS_C3_Report.pdf   # compiled report
    ├── Fairness_AI_G7_T4_presentation.pdf
    └── figures/                   # result figures
```

## Notes

- Joint work on model fairness (group G7,
  T4). Notebooks and adapters here are the parts written by me; upstream
  reference pipelines (the cloned `TEMPO-BIAS` repo) are intentionally not
  included.
- A hardcoded OpenRouter API key that used to sit as a fallback in
  `sentiment_openrouter.ipynb` has been removed; the key is now read exclusively
  from `OPENROUTER_API_KEY`.
- Evaluation output folders (`per_entity_llm*/`, `data/`, `data 2/`) and model
  weights are excluded from version control.

## Rebuild grouped counts from authorized exports

Run `python3 build_counts.py MODEL_ROOT METADATA.csv rebuilt.csv`. The metadata needs Name and Region columns. Each model folder contains one CSV per entity with spaces replaced by underscores and a predicted_sentiment or sentiment column. Only model names from the reference table and entities matching the metadata are included. The command refuses to overwrite an existing output.

## Label distribution

![Sentiment labels in the archived ChatGPT analysis](docs/figures/chatgpt_label_dist.png)

The label mix gives directional context to the entropy scores. See the [original analysis materials](docs/) for the experiment scope.
