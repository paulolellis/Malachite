
import torch
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, losses, InputExample
from data import PairDataset

def train_whitebox(data_path="pairs.jsonl",
                   base="sentence-transformers/all-MiniLM-L6-v2",
                   epochs=2, bsz=64, lr=2e-5, device="cpu", show_progress=False, verbose=True):
    ds = PairDataset(data_path)
    samples = []
    for q, p, _ in ds:
        if isinstance(q, str) and isinstance(p, str) and q.strip() and p.strip():
            samples.append(InputExample(texts=[q, p]))

    if verbose:
        print(f"[whitebox] loaded {len(samples)} training pairs from {data_path}")
        if len(samples) > 0:
            print(f"[whitebox] example pair: {samples[0].texts}")

    if len(samples) < 2:
        raise ValueError(f"Not enough training pairs ({len(samples)}). "
                         f"Generate more pairs or lower batch size to 1.")

    bsz = max(1, min(bsz, len(samples)))
    if verbose:
        print(f"[whitebox] using batch size: {bsz}")

    # patch lellis
    # dl = DataLoader(samples, batch_size=bsz, shuffle=True, drop_last=False)
    dl = DataLoader(samples, batch_size=bsz, shuffle=True, drop_last=False,
                    num_workers=0, pin_memory=False)
    import torch; torch.set_num_threads(1)

    model = SentenceTransformer(base, device=device)
    loss = losses.MultipleNegativesRankingLoss(model)

    total_steps = (len(dl) * epochs)
    warmup = max(10, int(0.1 * total_steps))

    if verbose:
        print(f"[whitebox] total steps: {total_steps}, warmup: {warmup}, epochs: {epochs}, device: {device}")

    model.fit(
        train_objectives=[(dl, loss)],
        epochs=epochs,
        optimizer_params={ "lr": lr },
        warmup_steps=warmup,
        show_progress_bar=show_progress
    )
    return model
