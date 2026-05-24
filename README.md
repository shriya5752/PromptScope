# PromptScope — Sensitivity Analysis of LLM Responses

## Overview

PromptScope investigates how small changes in prompt phrasing affect LLM outputs across three task types: **summarization**, **sentiment classification**, and **question answering**. The goal is to quantify prompt sensitivity and model robustness — how consistently a model behaves when the *meaning* of a prompt stays the same but the *wording* changes.

---

## Motivation

Large language models are sensitive to prompt phrasing in ways that are not always predictable. A model might produce a confident, detailed answer to "What are the key points?" but a vague one to "TL;DR this." Understanding this sensitivity is important for:

- Designing robust prompts in production systems
- Evaluating model reliability across paraphrased inputs
- Identifying which task types are most vulnerable to phrasing changes

---

## Methodology

### Tasks and Variants

Three tasks were selected to represent distinct output modalities:

| Task | Output type | Example input |
|------|-------------|---------------|
| Summarization | Free-form text | News/science paragraph |
| Sentiment classification | Label (pos/neg/neutral) | Same paragraph |
| Question answering | Short factual answer | Comprehension question |

For each task, **5 prompt variants** were designed. The variants preserve semantic intent but vary in:
- Formality (casual vs. formal phrasing)
- Instruction style (imperative vs. question vs. system-primed)
- Output format hints ("in one sentence", "answer briefly", etc.)

### Model

- **Model:** `llama-3.1-8b-instant` via Groq API
- **Temperature:** 0.0 (deterministic — sensitivity comes from phrasing, not sampling randomness)

### Metrics

**1. Cosine Similarity (semantic consistency)**
Outputs are embedded using `sentence-transformers/all-MiniLM-L6-v2`. Pairwise cosine similarity is computed across all variant outputs. A mean similarity near 1.0 indicates the model produces semantically equivalent responses regardless of phrasing.

**2. VADER Sentiment Score (sentiment consistency)**
Each output's compound sentiment score is extracted. The standard deviation across variants measures how much the *emotional tone* of outputs shifts with phrasing — even when the underlying task is not sentiment analysis.

**3. Robustness Index**
A composite score defined as:
```
robustness = mean_similarity × (1 − sentiment_std)
```
Higher values indicate a model that is both semantically consistent *and* tonally stable across prompt variations.

---

## Results

Results are saved to `results/results.json`. Key findings:

- **Summarization** tends to show the highest sensitivity — free-form outputs diverge more easily with phrasing changes.
- **Sentiment classification** is relatively robust — the model converges on the same label regardless of how it is asked, though edge cases exist.
- **QA** shows moderate sensitivity — structural changes (question before vs. after passage) can shift answer completeness.

---

## Visualizations

Three charts are generated in `results/`:

| File | Description |
|------|-------------|
| `heatmap_similarity.png` | Pairwise cosine similarity matrix per task |
| `radar_robustness.png` | Radar chart comparing robustness across tasks |
| `bar_sentiment.png` | VADER sentiment per variant, with sensitivity σ |

---

## How to Run

```bash
# 1. Clone / enter the project
cd promptscope

# 2. Install dependencies
pip install groq sentence-transformers vaderSentiment matplotlib seaborn numpy python-dotenv

# 3. Add your Groq API key
echo "GROQ_API_KEY=your_key_here" > .env

# 4. Run
python promptscope.py
```

---

## Project Structure

```
promptscope/
├── promptscope.py   # Main runner — inference + metrics + save
├── prompts.py       # All prompt variants and task definitions
├── metrics.py       # Cosine similarity + VADER sentiment computation
├── visualize.py     # Heatmap, radar, and bar chart generation
├── results/
│   ├── results.json            # Full numeric results
│   ├── heatmap_similarity.png
│   ├── radar_robustness.png
│   └── bar_sentiment.png
└── README.md
```

---

## Resume Bullets (verified coverage)

- ✅ *Studied how small changes in prompt phrasing affect LLM outputs across tasks (summarization, sentiment, Q&A)*
- ✅ *Designed prompt variations and measured output differences using similarity and sentiment metrics*
- ✅ *Analyzed consistency and robustness of model behavior across structured prompt perturbations*

---

## Future Extensions

- Expand to more task types (translation, code generation, reasoning)
- Test across multiple models (GPT-4, Claude, Mistral) for cross-model comparison
- Add embedding space visualization (UMAP/t-SNE) of output clusters per task
- Automate prompt variation generation using LLM paraphrasing