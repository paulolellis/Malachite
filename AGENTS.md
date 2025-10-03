# Repository Guidelines

## Project Structure & Module Organization
- Core hybrid retriever lives in `mafin.py`, blending learned embeddings with Ollama outputs.
- Training utilities sit in `whitebox_train.py` and `blackbox_ollama.py`; FAISS helpers live in `index_faiss.py`.
- CLI workflows: `chat_mafin.py` provides an interactive console, `eval_mafin.py` and `eval_supervised.py` report recall metrics, and `pdf_to_pairs.py` seeds corpora from PDFs.
- Keep `.jsonl` datasets in the repo root; store raw sources under `pdfs/` and commit only small samples like `example_pairs.jsonl`.

## Build, Test, and Development Commands
- `python3 -m venv .venv && source .venv/bin/activate` — create and enter a virtual environment.
- `pip install -r requirements.txt` — install Python dependencies (faiss, sentence-transformers, requests).
- `python3 pdf_to_pairs.py --pdfs pdfs/*.pdf --out pairs.jsonl` — generate synthetic question/context pairs from local PDFs.
- `python3 convert_supervised_to_pairs.py --train train.jsonl --test test.jsonl --out_train pairs.train.jsonl --out_test pairs.test.jsonl` — reshape supervised QA logs for training.
- `python3 eval_mafin.py --pairs pairs.jsonl --lambda_bb 0.5 --bb_model nomic-embed-text` — compare hybrid vs. pure Ollama retrieval.

## Coding Style & Naming Conventions
- Follow PEP 8 (4-space indent, snake_case); reserve CamelCase for models such as `MAFin` and FAISS wrappers.
- Gate scripts with `if __name__ == "__main__":`, prefer pure functions, and add type hints on new public APIs.
- Normalize embeddings to float32 immediately and use f-strings for diagnostics or logging.

## Testing Guidelines
- Add `pytest` suites under `tests/`, mirroring module names (`test_mafin.py`, `test_pdf_to_pairs.py`).
- Cover chunking boundaries, embedding normalization, and FAISS search behavior with lightweight fixtures from `example_pairs.jsonl`.
- Run `python3 -m pytest`; capture expected recall deltas in test docstrings when asserting evaluation metrics.

## Commit & Pull Request Guidelines
- Write imperative commit titles ≤72 chars (e.g., `Document Ollama workflows`) and expand rationale in the body when touching multiple files.
- PRs should cite the problem, summarize changes, list verification commands, and link issues or follow-up items; include metric snapshots or console excerpts when relevant.

## Sample Local Workflows
- RAG quickstart: `python3 chat_mafin.py --pairs pairs.jsonl --bb_model nomic-embed-text --lambda_bb 0.6` opens an interactive retriever using local Ollama.
- Vector-store sanity check: load pairs, call `mafin.MAFin(...).encode(docs)`, then feed into `index_faiss.FaissIP` for similarity queries.
- Agentic extensions: import `blackbox_ollama.embed_ollama` inside your orchestrator to fetch embeddings on demand, and version corpora by date in `pdfs/` for reproducibility.
