import requests, numpy as np

def l2norm(x):
    n = np.linalg.norm(x, 2) + 1e-12
    return x / n

def embed_ollama(texts, model="nomic-embed-text"):
    """Call local Ollama embeddings endpoint. Requires:
    - ollama running locally
    - a model that supports /api/embeddings (e.g., nomic-embed-text, all-minilm, mxbai-embed-large)
    """
    url = "http://localhost:11434/api/embeddings"
    out = []
    for t in texts:
        r = requests.post(url, json={"model": model, "prompt": t}, timeout=120)
        r.raise_for_status()
        v = np.array(r.json()["embedding"], dtype="float32")
        out.append(l2norm(v))
    return np.vstack(out).astype("float32")
