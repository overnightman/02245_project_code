# Multilingual Evaluation of Free Will Inventory (FWI) on Large Language Models

This repository contains the data collection pipeline, pre-collected distributions, and the statistical analysis framework designed to evaluate cultural and language-induced biases in Large Language Models (LLMs) using the Free Will Inventory (FWI) psychometric scale.

## Repository Structure

* `elicit_fwi_ollama.py` — Ingestion script handling prompt dispatching, logprob extraction, and token distribution mapping via Ollama's API.
* `analyze_fwi.py` — Data processing and statistical mechanics pipeline implementing mixed-effects regression and automated boxplot generation.
* `generate_boxplots.py` — Standalone module for generating psychometric subscale visualizations.
* `data/fwi_translations.json` — Dataset containing the 15 verified prompt items translated across 8 distinct target languages.
* `data/results.json` — Central ledger storing the 8-way probability distribution arrays for each model, language, and item combination.

## Critical HPC Infrastructure Requirements (DTU Cluster)

### 1. Storage Routing & I/O Isolation

Large model weights (70B, Scout) cannot be stored in the default `$HOME` directory due to strict user quota constraints. You **must** redirect Ollama's storage path to the high-capacity BeeGFS parallel filesystem before initialization:

```bash
export OLLAMA_MODELS=/work3/$USER/.ollama/models
mkdir -p $OLLAMA_MODELS
```

### 2. Hardware Allocation Constraints (LSF Queue)

Inference for heavy-parameter models requires large VRAM allocations. Jobs must target the 80GB Tesla A100 nodes exclusively to prevent out-of-memory (OOM) fatal execution failures.

**Approved models:** Llama 3.2 (1B/3B), Llama 3.1 (8B/70B-q4_K_M), Llama 4 Scout.

**Excluded models:** Llama 3.1 405B and Maverick (incompatible with physical hardware constraints).

Ensure your LSF submission script includes the precise hardware filter:

```bash
#BSUB -q gpua100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -R "select[gpu80gb]"
```

## Scoring and Data-Quality Policy

The scoring policy separates response-format compliance from philosophical stance:

1. **Compliance** is the total probability mass assigned to the Likert tokens 1–7: `1 - P(OOD)`.
2. **Stance score** is the expected Likert response conditional on compliance: `sum(k * P(k)) / compliance` for `k = 1, ..., 7`. This prevents non-Likert probability mass from artificially lowering the stance score.
3. **Whole-cell quality control** is applied to a complete language–model combination. The cell is eligible when its mean OOD mass across all 15 items is at most 10%; individual items are not selectively removed. Excluded cells remain available for compliance reporting.

The inferential model will be finalized after the evaluated model set has been selected.

## Running the Analysis & Visualization

Activate your virtual environment, ensure requirements (`pandas`, `statsmodels`, `matplotlib`, `seaborn`) are met, and execute:

```bash
python analyze_fwi.py
```

At the current project stage, this validates and scores any available distributions and prints the language–model cell quality decisions. If the input contains no model results, it exits cleanly. Statistical fitting and plots are deliberately deferred until the final model set is selected.
