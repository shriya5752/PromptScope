"""
PromptScope — Sensitivity Analysis of LLM Responses
=====================================================
Run: python promptscope.py
Requires: GROQ_API_KEY in .env or environment
"""

import os, json, time
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

from prompts import TASKS, VARIANT_LABELS
from metrics import compute_metrics
import visualize

load_dotenv()

GROQ_MODEL   = "llama-3.1-8b-instant"
RESULTS_DIR  = Path("results")
RESULTS_FILE = RESULTS_DIR / "results.json"

def build_prompt(template: str, task: dict) -> str:
    return template.format(
        input=task["input"],
        question=task.get("question", "")
    )

def call_llm(client: Groq, prompt: str) -> str:
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,   # deterministic — we want sensitivity from phrasing, not randomness
        max_tokens=256,
    )
    return response.choices[0].message.content.strip()

def run_inference(client: Groq) -> dict:
    raw_outputs = {}
    for task_name, task_data in TASKS.items():
        print(f"\n[Inference] Task: {task_name}")
        outputs = []
        for i, variant_template in enumerate(task_data["variants"]):
            prompt = build_prompt(variant_template, task_data)
            label  = VARIANT_LABELS[task_name][i]
            print(f"  Variant {i+1} ({label})...", end=" ", flush=True)
            output = call_llm(client, prompt)
            outputs.append(output)
            print(f'→ "{output[:60]}..."' if len(output) > 60 else f'→ "{output}"')
            time.sleep(0.3)   # stay well within free-tier rate limits
        raw_outputs[task_name] = outputs
    return raw_outputs

def run_metrics(raw_outputs: dict) -> dict:
    results = {}
    for task_name, outputs in raw_outputs.items():
        print(f"\n[Metrics] Task: {task_name}")
        m = compute_metrics(outputs)
        results[task_name] = {**m, "outputs": outputs}
        print(f"  Mean similarity : {m['mean_similarity']:.4f}")
        print(f"  Sentiment std   : {m['sentiment_std']:.4f}")
        print(f"  Robustness index: {m['robustness_index']:.4f}")
    return results

def print_summary(results: dict):
    print("\n" + "="*55)
    print("  PROMPTSCOPE — RESULTS SUMMARY")
    print("="*55)
    for task, r in results.items():
        print(f"\n  {task.upper()}")
        print(f"    Mean output similarity : {r['mean_similarity']:.4f}  (1.0 = identical)")
        print(f"    Sentiment sensitivity  : {r['sentiment_std']:.4f}  (0.0 = fully stable)")
        print(f"    Robustness index       : {r['robustness_index']:.4f}  (higher = more robust)")
        print(f"    Outputs:")
        for label, out in zip(VARIANT_LABELS[task], r["outputs"]):
            print(f"      [{label:15s}] {out[:70]}{'...' if len(out)>70 else ''}")
    print("\n" + "="*55)

def main():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found. Add it to a .env file: GROQ_API_KEY=gsk_...")

    client = Groq(api_key=api_key)
    RESULTS_DIR.mkdir(exist_ok=True)

    print("="*55)
    print("  PromptScope — starting run")
    print(f"  Model : {GROQ_MODEL}")
    print("="*55)

    raw_outputs = run_inference(client)
    results     = run_metrics(raw_outputs)

    # Persist results
    save_data = {
        task: {k: v for k, v in r.items() if k != "similarity_matrix"}
        | {"similarity_matrix": r["similarity_matrix"]}
        for task, r in results.items()
    }
    with open(RESULTS_FILE, "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"\n[Save] Results written to {RESULTS_FILE}")

    print_summary(results)
    visualize.generate_all(results, VARIANT_LABELS, RESULTS_DIR)

    print("\n✓ PromptScope complete. Charts saved to results/")

if __name__ == "__main__":
    main()