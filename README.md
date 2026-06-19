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

## Statistical Analysis Pipeline

The analysis pipeline enforces two strict structural corrections over naive ANOVA approaches:

1. **OOD threshold filtering** — Models under 3B parameters regularly fail formatting instructions in non-English prompts (e.g., Llama 1B in Thai exhibits a 40% out-of-distribution response rate). The pipeline mechanically isolates data, dropping any experimental cell where OOD > 0.10.
2. **Mixed-effects modeling** — Since the 5 items within each FWI subscale are highly correlated by psychometric design, treating them as independent observations violates basic statistical assumptions. The script uses `statsmodels.formula.api.mixedlm`, defining the psychometric item as a random effect to correctly adjust the variance calculations.

## Running the Analysis & Visualization

Activate your virtual environment, ensure requirements (`pandas`, `statsmodels`, `matplotlib`, `seaborn`) are met, and execute:

```bash
python analyze_fwi.py
```

This outputs the mixed-effects regression summaries to standard output and exports high-definition boxplots (`results_boxplot_[SUBSCALE].png`) to disk.
