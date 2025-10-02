import torch
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, losses, InputExample
from data import PairDataset

def train_whitebox(data_path="pairs.jsonl",
                   base="sentence-transformers/all-MiniLM-L6-v2",
                   epochs=2, bsz=64, lr=2e-5, device="cpu", show_progress=False):
    ds = PairDataset(data_path)
    samples = []
    for q, p, _ in ds:
        samples.append(InputExample(texts=[q, p]))
    if len(samples) == 0:
        raise ValueError("No samples found in pairs file.")
    dl = DataLoader(samples, batch_size=bsz, shuffle=True, drop_last=True)
    model = SentenceTransformer(base, device=device)
    loss = losses.MultipleNegativesRankingLoss(model)
    warmup = max(10, int(0.1 * len(dl) * epochs))
    model.fit(
        train_objectives=[(dl, loss)],
        epochs=epochs,
        optimizer_params={"lr": lr},
        warmup_steps=warmup,
        show_progress_bar=show_progress
    )
    return model
