import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_model = None
_analyzer = None
_use_tfidf = False

def get_embedder():
    """
    Primary: sentence-transformers all-MiniLM-L6-v2 (needs internet on first run).
    Fallback: TF-IDF vectors via sklearn (always available offline).
    """
    global _model, _use_tfidf
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer
            print("  Loading sentence-transformers model (all-MiniLM-L6-v2)...")
            _model = SentenceTransformer("all-MiniLM-L6-v2")
            _use_tfidf = False
            print("  sentence-transformers loaded.")
        except Exception as e:
            print(f"  sentence-transformers unavailable ({e.__class__.__name__}). Falling back to TF-IDF.")
            from sklearn.feature_extraction.text import TfidfVectorizer

            class TfidfEmbedder:
                def encode(self, texts):
                    vec = TfidfVectorizer().fit_transform(texts)
                    return vec.toarray()

            _model = TfidfEmbedder()
            _use_tfidf = True
    return _model

def get_analyzer():
    global _analyzer
    if _analyzer is None:
        _analyzer = SentimentIntensityAnalyzer()
    return _analyzer

def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

def compute_metrics(outputs: list[str]) -> dict:
    """
    Given a list of model outputs (one per prompt variant), compute:
    - pairwise cosine similarity matrix
    - mean pairwise similarity (consistency score)
    - VADER compound sentiment per output
    - sensitivity score = std dev of sentiment scores
    """
    embedder = get_embedder()
    analyzer = get_analyzer()

    embeddings = embedder.encode(outputs)

    n = len(outputs)
    sim_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            sim_matrix[i][j] = cosine_similarity(embeddings[i], embeddings[j])

    # Mean similarity across all pairs (excluding self-similarity diagonal)
    off_diag = sim_matrix[~np.eye(n, dtype=bool)]
    mean_similarity = float(np.mean(off_diag))

    # Sentiment
    sentiments = [analyzer.polarity_scores(o)["compound"] for o in outputs]
    sentiment_std = float(np.std(sentiments))

    # Robustness index: high sim + low sentiment variance = robust
    robustness = mean_similarity * (1 - sentiment_std)

    return {
        "similarity_matrix": sim_matrix.tolist(),
        "mean_similarity": mean_similarity,
        "sentiments": sentiments,
        "sentiment_mean": float(np.mean(sentiments)),
        "sentiment_std": sentiment_std,
        "robustness_index": robustness,
    }