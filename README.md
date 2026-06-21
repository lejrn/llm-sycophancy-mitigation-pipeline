# LLM Sycophancy Mitigation Pipeline

Portfolio demo of a **preference-data + fine-tuning workflow** to reduce model sycophancy: annotators rewrite overly agreeable responses, label severity and type, then data is cleaned and used to retrain / align the model with measurable metrics.

**This is a small-scale example** with 10 synthetic rows. It does not reproduce the data, the size or the results of any real project. The workflow it shows: an annotation team produces **less sycophantic rewrites** with **ordinal severity labels** (none → severe) and **type tags** (flattery, excessive agreement, over-apology, etc.), followed by cleaning, training, and eval gates.

> **Synthetic data only.** Demonstrates stack and automation, not proprietary corpora.

---

## Production workflow

```
Annotators rewrite responses + label sycophancy level/type
        │
        ▼
  Inter-annotator merge (majority vote / adjudication queue)
        │
        ▼
  Clean (dedup, min quality, drop ambiguous 50/50 splits)
        │
        ▼
  Build preference pairs (sycophantic vs direct/helpful)
        │
        ▼
  Align model — SFT on preferred responses, or DPO/ORPO (TRL)
        │
        ▼
  Eval — sycophancy rate, win-rate vs baseline, slice by prompt type
```

### Typical company stack

| Layer | Tools |
|-------|-------|
| Annotation | Argilla, Label Studio, internal review UI with side-by-side diffs |
| Data | JSONL / Parquet, **pandas**, **pydantic**, DuckDB for QA queries |
| Training | **PyTorch**, **Transformers**, **TRL** (DPO, SFTTrainer), **PEFT** |
| Preference data | `prompt`, `chosen`, `rejected` triples (HF datasets format) |
| Tracking | ClearML, MLflow, W&B |
| Eval | Held-out prompts, LLM-as-judge (with human calibration), **promptfoo** |
| Release gate | Block if sycophancy rate on eval set regresses |

### Models

- **Base chat model** (e.g. 7B instruct) + **LoRA** for cost-efficient alignment
- **DPO** when you have clear preferred vs dispreferred pairs
- **SFT** when annotators only provide the improved response

This demo runs **preference-pair ingest + cleaning + a sklearn proxy classifier** on response text features for CI; `configs/trl_dpo.yaml` documents the TRL production path.

---

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/run_pipeline.py --data-dir data/samples --out artifacts/
cat artifacts/metrics.json | python -m json.tool

pytest
```

---

## Engineering work per milestone

1. **Rubric design** - define sycophancy levels 0-3 and types (flattery, agreement_bias, over_apology, …)
2. **Annotation UI export** - chosen/rejected response pairs per prompt
3. **IA agreement** - Cohen's kappa monitoring, route low-agreement rows to adjudication
4. **Training job** - TRL DPO or SFT with reproducible configs
5. **Metrics dashboard** - sycophancy rate, category slices, regression vs prior model version
6. **Rollback** - keep N-1 checkpoint if eval gate fails

---

## Layout

```
data/samples/           # synthetic preference + label exports
src/pipeline/           # ingest, clean, pairs, train proxy, eval
scripts/run_pipeline.py
configs/trl_dpo.yaml
tests/
```

## License

MIT
