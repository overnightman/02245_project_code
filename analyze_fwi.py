import pandas as pd
import json
import statsmodels.formula.api as smf

# Ingestion and DataFrame Transformation
def load_and_preprocess(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    records = []
    # Parse through languages, models, and items
    for lang, models in data.items():
        if lang in ['items', 'system_prompt']: continue
        for model_name, dists in models.items():
            for i, dist in enumerate(dists): # Apply OOD isolation threshold (e.g., 10% for the 1B model) 
                ood = dist[7]  # 8th value is the OOD bucket
                if ood <= 0.10: # Calculate the expected value (weighted average)
                    score = sum((j + 1) * prob for j, prob in enumerate(dist[:7]))
                    records.append({
                        'lang': lang,
                        'model': model_name,
                        'item': i,
                        'score': score
                    })
    return pd.DataFrame(records)

# Statistical Mechanics = Mixed-Effects Model
def run_analysis(df):
    # 'item' is treated as a random effect to handle internal correlation
    model = smf.mixedlm("score ~ lang * model", df, groups=df["item"])
    result = model.fit()
    print(result.summary())

# Execution Sequence
df = load_and_preprocess('data/results.json')
run_analysis(df)