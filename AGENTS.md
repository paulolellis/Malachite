# Repository Guidelines

## Project Structure & Module Organization
The repository is flat: core retrieval logic lives in `mafin.py`, blending Ollama embeddings (`blackbox_ollama.py`) with Sentence-Transformers outputs (`whitebox_train.py`). PDF ingestion sits in `pdf_to_pairs.py`; FAISS helpers in `index_faiss.py`. Evaluation entry points are `eval_mafin.py` and the placeholder `main.py`. Keep datasets such as `pairs.jsonl` in the repo root or a dedicated `data/` directory and commit only small samples like `example_pairs.jsonl`. Group new features into top-level modules or a package once a script outgrows a single responsibility.

## Build, Test, and Development Commands
Use Python 3.12+. Bootstrap a virtual environment with `python -m venv .venv && source .venv/bin/activate`. Install dependencies via `pip install -r requirements.txt`. Generate training pairs from PDFs using `python pdf_to_pairs.py --pdfs pdfs/*.pdf --out pairs.jsonl`. Train and evaluate MAFin combinations with `python eval_mafin.py --pairs pairs.jsonl --lambda_bb 0.5 --bb_model nomic-embed-text`. 
## Coding Style & Naming Conventions
Follow PEP 8 with 4-space indentation and snake_case for functions, modules, and local variables (e.g., `make_pairs_from_pdfs`). Reserve CamelCase for classes such as `MAFin`. Prefer explicit imports and type hints for new public functions. Keep helper logic small and pure, returning data instead of printing; command-line interfaces should gate execution behind `if __name__ == "__main__":`. Use f-strings for user-facing messages and maintain numpy arrays in float32 to align with existing code.

## Testing Guidelines
The project currently lacks automated tests; add `pytest` suites under a new `tests/` directory. Name files `test_<module>.py` and mirror repository structure. Focus on deterministic components: chunking behavior in `pdf_to_pairs.py`, embedding normalization in `mafin.py`, and FAISS wrappers. Run suites with `python -m pytest` and add lightweight fixtures leveraging `example_pairs.jsonl`. Document expected recall targets when introducing regression tests for evaluation scripts.

## Commit & Pull Request Guidelines
Although the Git history is empty, adopt concise, imperative commit titles (`Add FAISS query CLI`) and include context in the body when touching multiple modules. In pull requests, provide: problem statement, summary of functional changes, verification steps (commands run, metrics), and any screenshots of evaluation outputs. Link issues or TODO references inline and call out follow-up work explicitly to make agent handoffs easy.

## Environment & Integration Notes
All embedding calls expect a local Ollama daemon with the `nomic-embed-text` model ready. Start it with `ollama run nomic-embed-text` before training or evaluation. Use `--device mps` only on Apple Silicon; default to CPU for reproducibility. Keep credentials outside the repo when customizing remote clients.
