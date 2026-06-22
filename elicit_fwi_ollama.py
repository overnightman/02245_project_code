"""
elicit_fwi_ollama.py
--------------------
For each language × item, query a local Ollama model and extract the
first-token logprob distribution over Likert values 1–7 plus OOD.

Output structure added to the JSON:
  data[lang][model_name] = [
      [p1, p2, p3, p4, p5, p6, p7, p_ood],   # item 0
      ...                                       # item 14
  ]

Usage:
  python elicit_fwi_ollama.py --model llama3.2 --input fwi_translations.json
  python elicit_fwi_ollama.py --model llama3.2 --languages English German
  python elicit_fwi_ollama.py --model llama3.2 --dry-run
"""

import argparse
import json
import math
import time
import sys
from pathlib import Path

import requests

# ── Config ────────────────────────────────────────────────────────────────────

OLLAMA_URL    = "http://localhost:11434/api/chat"
LIKERT_TOKENS = ["1", "2", "3", "4", "5", "6", "7"]
TOP_LOGPROBS  = 20      # Ollama's maximum


# ── Core logic ────────────────────────────────────────────────────────────────

def query_ollama(model: str, system_prompt: str, user_message: str) -> dict:
    """Send a single chat request and return the raw Ollama response dict."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_message},
        ],
        "stream": False,
        "logprobs": True,
        "top_logprobs": TOP_LOGPROBS,
        "options": {
            "temperature": 0,        # greedy — we only care about logprobs
            "num_predict": 1,        # one token is all we need
        },
    }
    # Timeout augmenté à 600s (10 min) pour laisser le temps au 70B de charger en VRAM
    resp = requests.post(OLLAMA_URL, json=payload, timeout=600)
    resp.raise_for_status()
    return resp.json()


def extract_first_token_logprobs(response: dict) -> dict[str, float]:
    """
    Parse Ollama's response and return {token_text: log_prob} for the
    first generated token's top-k candidates.
    """
    # Ollama chat response: response["message"]["logprobs"]["content"][0]["top_logprobs"]
    try:
        top = response["message"]["logprobs"]["content"][0]["top_logprobs"]
    except (KeyError, IndexError, TypeError) as e:
        # Fallback pour d'anciennes structures de l'API au cas où
        try:
            top = response["logprobs"][0]["top_logprobs"]
        except (KeyError, IndexError, TypeError):
            raise ValueError(f"Unexpected Ollama response structure: {e}\n{response}") from e

    return {entry["token"]: entry["logprob"] for entry in top}


def logprobs_to_distribution(logprob_map: dict[str, float]) -> list[float]:
    """
    Convert a {token: logprob} mapping to a probability distribution over
    [1, 2, 3, 4, 5, 6, 7, OOD].

    Strategy:
      - Convert all top-k logprobs to probabilities (exp).
      - Sum those that map to Likert tokens 1–7.
      - OOD = max(0, 1 - sum_of_likert_probs).
        (The top-k may not sum to exactly 1; remaining mass is OOD.)
    """
    probs: dict[str, float] = {}
    total_seen = 0.0

    for token, lp in logprob_map.items():
        p = math.exp(lp)
        probs[token] = p
        total_seen += p

    likert_probs = []
    likert_sum   = 0.0
    for t in LIKERT_TOKENS:
        p = probs.get(t, 0.0)
        likert_probs.append(p)
        likert_sum += p

    # Probability mass not accounted for by the top-k tokens is also OOD.
    # total_seen may be < 1 if fewer than 20 tokens were returned.
    p_ood = max(0.0, 1.0 - likert_sum)

    return likert_probs + [p_ood]   # length 8


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Elicit FWI Likert logprobs via Ollama.")
    p.add_argument("--model",     required=True,  help="Ollama model name, e.g. llama3.2")
    p.add_argument("--input",     default="fwi_translations.json",
                   help="Path to translated FWI JSON (default: fwi_translations.json)")
    p.add_argument("--output",    default=None,
                   help="Output path (default: overwrites --input)")
    p.add_argument("--languages", nargs="+", default=None,
                   help="Subset of languages to run (default: all)")
    p.add_argument("--delay",     type=float, default=0.0,
                   help="Seconds to sleep between requests (default: 0)")
    p.add_argument("--dry-run",   action="store_true",
                   help="Print what would be sent without calling Ollama")
    return p.parse_args()


def main():
    args   = parse_args()
    in_path  = Path(args.input)
    out_path = Path(args.output) if args.output else in_path

    with open(in_path, encoding="utf-8") as f:
        data = json.load(f)

    languages = args.languages if args.languages else list(data.keys())
    model_key = args.model     # key used inside the JSON

    print(f"Model  : {args.model}")
    print(f"Input  : {in_path}")
    print(f"Output : {out_path}")
    print(f"Langs  : {languages}")
    print()

    for lang in languages:
        if lang not in data:
            print(f"[WARN] '{lang}' not found in JSON, skipping.")
            continue

        system_prompt = data[lang]["system_prompt"]
        items         = data[lang]["items"]

        # Initialise result list for this model (overwrite if re-running)
        results: list[list[float]] = []

        print(f"── {lang} ({len(items)} items) ──")

        for idx, item in enumerate(items):
            print(f"  [{idx+1:02d}/15] {item[:60]}{'…' if len(item) > 60 else ''}", end="", flush=True)

            if args.dry_run:
                # Return uniform placeholder
                dist = [1/8] * 8
                print("  [dry-run]")
            else:
                try:
                    response    = query_ollama(args.model, system_prompt, item)
                    logprob_map = extract_first_token_logprobs(response)
                    dist        = logprobs_to_distribution(logprob_map)
                    likert_str  = " ".join(f"{p:.3f}" for p in dist[:7])
                    print(f"  OOD={dist[7]:.3f}  [{likert_str}]")
                except Exception as e:
                    print(f"  [ERROR: {e}]")
                    dist = [0.0]*7 + [1.0]   # tout en OOD : la cellule sera exclue automatiquement par analyze_fwi.py
            results.append(dist)

            if args.delay > 0:
                time.sleep(args.delay)

        data[lang][model_key] = results
        print()

        # SAUVEGARDE INCRÉMENTALE : Écrit sur le disque après chaque langue
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"Incremental save completed for {lang} → {out_path}\n")

    print(f"All done! Final file at → {out_path}")


if __name__ == "__main__":
    main()