import faiss
import numpy as np

class FaissIP:
    def __init__(self, dim):
        self.index = faiss.IndexFlatIP(dim)

    def add(self, X):
        self.index.add(X.astype("float32"))

    def search(self, Q, k=10):
        return self.index.search(Q.astype("float32"), k)
