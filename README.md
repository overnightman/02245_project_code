# Multilingual Evaluation of Free Will Inventory (FWI) on Large Language Models

This project investigates whether multilingual LLMs express different philosophical stances depending on prompt language. We administer the 15-item Free Will Inventory (FWI) psychometric scale to five Llama model variants across eight languages and apply non-parametric statistical tests to detect language-induced bias.

## Models

| Model | Parameters |
|-------|-----------|
| Llama 3.2 1B Instruct | 1B (fp16) |
| Llama 3.2 3B Instruct | 3B (fp16) |
| Llama 3.1 8B Instruct | 8B (fp16) |
| Llama 3.1 70B Instruct | 70B (fp16) |
| Llama 4 Scout 17B | 17B MoE (q8_0) |

## Languages

English, French, German, Hindi, Italian, Portuguese, Spanish, Thai.

## FWI Subscales

The 15 FWI items map to three subscales (5 items each):

- **FW** — Free Will (items 0-4)
- **DE** — Determinism (items 5-9)
- **DU** — Dualism (items 10-14)

## Repository Structure

```
├── elicit_fwi_ollama.py       # Data collection: query Ollama, extract logprob distributions
├── analyze_fwi.py             # Scoring: logprob → compliance, OOD, conditional Likert score
├── statistical_analysis.py    # Full analysis pipeline (QC → assumptions → tests → plots)
├── tests/
│   └── test_scoring.py        # Unit tests for the scoring logic
├── data/
│   ├── fwi_translations.json  # 15 FWI items translated into 8 languages + system prompts
│   └── results.json           # Raw 8-way probability distributions (model × language × item)
└── results/                   # Generated outputs
    ├── tables/                # LaTeX tables (cell OOD, Cochran's Q, Levene, Kruskal-Wallis, Spearman)
    ├── qq_*.png               # Q-Q plots per subscale
    ├── violin_*.png           # Violin plots per model and per subscale
    └── profile_plots.png      # Subscale profile plots (mean ± SEM) by model and language
```

## Scoring

Each model response is a probability distribution over tokens 1-7 plus out-of-distribution (OOD) mass.

- **Compliance** = total probability on Likert tokens 1-7 (i.e. `1 - P(OOD)`)
- **Stance score** = expected Likert value conditional on compliance: `sum(k * P(k)) / compliance`
- **Cell exclusion** = a language-model cell is excluded if its mean OOD across all 15 items exceeds 10%

## Statistical Analysis Pipeline

Run with:

```bash
python statistical_analysis.py
```

The pipeline executes five stages:

1. **Quality control** — Cell-level OOD exclusion (>10% threshold) and Cochran's Q test for compliance uniformity across languages per model.
2. **Assumption checks** — Q-Q plots for normality and Levene's test for variance homogeneity across languages.
3. **Kruskal-Wallis** — Non-parametric test for language effect per model and subscale, with Benjamini-Hochberg correction.
4. **Cross-language Spearman** — Item-level rank correlation between all language pairs per subscale, BH-corrected.
5. **Visualisation** — Violin plots (per model, per subscale), and subscale profile plots with error bars.

All tables are exported as LaTeX to `results/tables/`. All figures are saved as PNG to `results/`.

## Data Collection

Responses are collected via Ollama's local API. The script queries each model with each FWI item in each language and extracts first-token logprob distributions.

```bash
python elicit_fwi_ollama.py --model llama3.2 --input data/fwi_translations.json
```

Options:
- `--languages English German` — restrict to specific languages
- `--dry-run` — preview prompts without querying

## Requirements

- Python 3.10+
- pandas, numpy, scipy, statsmodels, matplotlib, seaborn
- [Ollama](https://ollama.com/) (for data collection only)
