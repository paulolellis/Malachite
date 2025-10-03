import numpy as np
from blackbox_ollama import embed_ollama

class MAFin:
    def __init__(self, white_model, lambda_bb=0.5, bb_model="nomic-embed-text", device="cpu"):
        self.wm = white_model
        self.lmb = float(lambda_bb)
        self.bb_model = bb_model
        self.device = device

    def encode(self, texts):
        E_bb = embed_ollama(texts, model=self.bb_model)  # [N, d_bb], L2-normalized
        E_w = self.wm.encode(texts,
                             device=self.device,
                             convert_to_tensor=False,
                             normalize_embeddings=True)         # [N, d_w], L2-normalized
        a = np.sqrt(self.lmb).astype("float32")
        b = np.sqrt(1.0 - self.lmb).astype("float32")
        E = np.concatenate([a * E_bb, b * E_w], axis=1).astype("float32")
        # re-normalize combined vector to use dot-product as cosine
        E /= (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
        return E.astype("float32")
