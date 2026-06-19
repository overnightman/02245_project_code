import json
import math
from numbers import Real

import pandas as pd
import statsmodels.formula.api as smf


LIKERT_VALUES = tuple(range(1, 8))
METADATA_FIELDS = {"items", "system_prompt"}

# Pre-registered data-quality rule. A language-model cell contains all FWI
# items collected for that combination. The whole cell is eligible only when
# its mean probability mass outside the 1-7 response scale is at most 10%.
CELL_MEAN_OOD_THRESHOLD = 0.10
PROBABILITY_TOLERANCE = 1e-6

SCORE_COLUMNS = [
    "lang",
    "model",
    "item",
    "score",
    "compliance",
    "ood",
    "cell_mean_ood",
    "cell_included",
]


def score_distribution(distribution):
    """Score one [P(1), ..., P(7), P(OOD)] probability distribution.

    ``compliance`` is the probability mass assigned to Likert responses 1-7.
    ``score`` is the expected Likert response conditional on being compliant:

        sum(k * P(k) for k in 1..7) / compliance

    Keeping these quantities separate prevents non-Likert probability mass
    from being interpreted as a lower philosophical-stance score.
    """
    if not isinstance(distribution, (list, tuple)) or len(distribution) != 8:
        raise ValueError("A response distribution must contain 8 probabilities")

    probabilities = []
    for probability in distribution:
        if (
            not isinstance(probability, Real)
            or isinstance(probability, bool)
            or not math.isfinite(probability)
            or probability < 0
        ):
            raise ValueError("Response probabilities must be finite, non-negative numbers")
        probabilities.append(float(probability))

    total_probability = sum(probabilities)
    if not math.isclose(
        total_probability,
        1.0,
        rel_tol=0.0,
        abs_tol=PROBABILITY_TOLERANCE,
    ):
        raise ValueError(
            f"Response probabilities must sum to 1; got {total_probability:.12g}"
        )

    likert_probabilities = probabilities[:7]
    compliance = sum(likert_probabilities)
    if compliance <= PROBABILITY_TOLERANCE:
        raise ValueError("Cannot calculate a stance score with zero Likert probability mass")

    weighted_sum = sum(
        value * probability
        for value, probability in zip(LIKERT_VALUES, likert_probabilities)
    )

    return {
        "score": weighted_sum / compliance,
        "compliance": compliance,
        "ood": probabilities[7],
    }


def prepare_scores(data, cell_mean_ood_threshold=CELL_MEAN_OOD_THRESHOLD):
    """Convert result JSON data into item scores and cell-quality decisions.

    All observations are returned, including observations in excluded cells,
    so compliance can be reported independently. ``cell_included`` applies the
    threshold to the mean OOD mass of the complete language-model cell; items
    are never selectively removed from within a cell.
    """
    if not 0 <= cell_mean_ood_threshold <= 1:
        raise ValueError("The cell mean OOD threshold must be between 0 and 1")
    if not isinstance(data, dict):
        raise ValueError("The results JSON must contain a language object")

    records = []
    for lang, language_data in data.items():
        if not isinstance(language_data, dict):
            raise ValueError(f"Language entry {lang!r} must be an object")

        expected_item_count = len(language_data.get("items", []))
        for model_name, distributions in language_data.items():
            if model_name in METADATA_FIELDS:
                continue
            if not isinstance(distributions, list):
                raise ValueError(f"Results for {lang}/{model_name} must be a list")
            if expected_item_count and len(distributions) != expected_item_count:
                raise ValueError(
                    f"Results for {lang}/{model_name} contain {len(distributions)} "
                    f"items; expected {expected_item_count}"
                )

            for item_index, distribution in enumerate(distributions):
                try:
                    item_score = score_distribution(distribution)
                except ValueError as error:
                    raise ValueError(
                        f"Invalid distribution for {lang}/{model_name}/item "
                        f"{item_index}: {error}"
                    ) from error

                records.append(
                    {
                        "lang": lang,
                        "model": model_name,
                        "item": item_index,
                        **item_score,
                    }
                )

    if not records:
        return pd.DataFrame(columns=SCORE_COLUMNS)

    scored = pd.DataFrame.from_records(records)
    scored["cell_mean_ood"] = scored.groupby(["lang", "model"])["ood"].transform(
        "mean"
    )
    scored["cell_included"] = (
        scored["cell_mean_ood"] <= cell_mean_ood_threshold
    )
    return scored[SCORE_COLUMNS]


def load_and_score(json_path, cell_mean_ood_threshold=CELL_MEAN_OOD_THRESHOLD):
    """Load UTF-8 result JSON and apply the scoring policy."""
    with open(json_path, "r", encoding="utf-8") as input_file:
        data = json.load(input_file)
    return prepare_scores(data, cell_mean_ood_threshold)


def load_and_preprocess(json_path):
    """Return scores from whole language-model cells that pass quality control."""
    scored = load_and_score(json_path)
    return scored.loc[scored["cell_included"]].copy()


# Statistical fitting remains separate from score definition. It will be
# revised once the final set of models and resulting factorial design are known.
def run_analysis(df):
    model = smf.mixedlm("score ~ lang * model", df, groups=df["item"])
    result = model.fit()
    print(result.summary())


def main():
    scored = load_and_score("data/results.json")
    if scored.empty:
        print("No model results found. The scoring policy is ready for future data.")
        return

    cell_quality = scored[
        ["lang", "model", "cell_mean_ood", "cell_included"]
    ].drop_duplicates()
    print(
        f"Scoring policy: conditional Likert expectation; whole-cell mean OOD "
        f"<= {CELL_MEAN_OOD_THRESHOLD:.0%}"
    )
    print(cell_quality.to_string(index=False))
    print("\nStatistical fitting deferred until the final model set is selected.")


if __name__ == "__main__":
    main()
