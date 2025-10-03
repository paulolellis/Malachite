# MAFin demo (Mac/CPU) — Ollama black-box + Sentence-Transformers white-box

## 1) Pré-requisitos
- macOS com Python 3.9+
- [Ollama](https://ollama.com) instalado e a correr localmente
- Um modelo de embeddings no Ollama, por exemplo:
  ```bash
  ollama pull nomic-embed-text
  # teste rápido
  ollama run nomic-embed-text
  ```

## 2) Instalação
No diretório deste projeto:
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Apple Silicon: pode tentar `device="mps"` mais tarde. Caso contrário use `cpu`.

## 3) Converter PDFs do GranTurismo7 em pares
Coloque seus PDFs numa pasta, por exemplo `./pdfs/`.
```bash
python pdf_to_pairs.py --pdfs pdfs/*.pdf --out pairs.jsonl
```
O script extrai texto, cria chunks e gera queries sintéticas simples dos próprios chunks.
O ficheiro `pairs.jsonl` terá linhas com:
```json
{"query": "...", "pos_doc": "..."}
```

## 4) Treinar a white-box e avaliar MAFin
```bash
# treino + avaliação rápida de recall@5
python eval_mafin.py --pairs pairs.jsonl --lambda_bb 0.5 --k 5 --bb_model nomic-embed-text --epochs 2 --device cpu
```
Saída esperada (exemplo):
```
Recall@5 black-box: 0.432
Recall@5 MAFin(λ=0.5): 0.511
```
Ajuste `--lambda_bb` em {0.2, 0.4, 0.5, 0.6, 0.8} e compare.

## 5) Uso como indexador para consulta manual
Depois de treinar a white-box com `eval_mafin.py` (que cria o modelo em memória), pode criar um pequeno script para indexar e consultar.
Exemplo minimalista (substitua pelo seu pipeline):
```python
from sentence_transformers import SentenceTransformer
from whitebox_train import train_whitebox
from mafin import MAFin
from index_faiss import FaissIP
from blackbox_ollama import embed_ollama

# docs = [...]
# wb = train_whitebox("pairs.jsonl", epochs=2, device="cpu")
# ma = MAFin(wb, lambda_bb=0.5, bb_model="nomic-embed-text", device="cpu")
# E_docs = ma.encode(docs)
# idx = FaissIP(E_docs.shape[1]); idx.add(E_docs)
# Q = ma.encode(["qual é o calendário do campeonato x?"])
# D, I = idx.search(Q, k=5)
```

## 6) Dicas de qualidade
- O script `pdf_to_pairs.py` é simples. Resultados melhoram se fornecer queries reais ou rótulos de relevância.
- Chunks maiores dão mais recall. Chunks menores ajudam precisão. Ajuste a heurística no script.
- Para produção, persista índices FAISS e cache de embeddings.
- Se quiser usar OpenRouter como black-box, substitua `embed_ollama` por um cliente HTTP do endpoint de embeddings do modelo escolhido. Mantenha L2 normalização.

## 7) Erros comuns
- Ollama não a correr: inicie com `ollama serve` ou `ollama run nomic-embed-text`.
- PDFs sem texto: alguns PDFs são imagens. Faça OCR antes (p.ex., `ocrmypdf`).

## 8) Licenças
- Respeite licenças dos modelos e dados.
