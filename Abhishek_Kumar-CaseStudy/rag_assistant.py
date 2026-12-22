"""
Offline "e-Office & GFR" Policy Assistant -- local RAG pipeline.

Everything runs on the local machine through Ollama (http://localhost:11434):
  * embeddings : nomic-embed-text
  * generation : qwen2.5:0.5b-instruct   (any small model can be swapped in)
No external API is called; the vector index is stored on disk as NumPy + JSON.

Pipeline
  1. load_documents()   -> read .txt / .md / .pdf policy files from a folder
  2. chunk_documents()  -> split into rule/section-aware chunks with citations
  3. VectorStore.build()-> embed chunks with Ollama and save to disk
  4. PolicyAssistant.ask() -> retrieve top-k chunks, ground the LLM, cite source

Usage
  python rag_assistant.py --rebuild              # (re)build the index
  python rag_assistant.py "your question"        # one-shot question
  python rag_assistant.py                        # interactive chat
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import requests

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
INDEX_DIR = BASE_DIR / "vector_store"

OLLAMA_URL = "http://localhost:11434"
LLM_MODEL = "qwen2.5:0.5b-instruct"
EMBED_MODEL = "nomic-embed-text"

CHUNK_SIZE = 800          # max characters per chunk (fallback splitter)
CHUNK_OVERLAP = 120       # overlap between consecutive fallback chunks
TOP_K = 3                 # chunks retrieved per question
MIN_SIMILARITY = 0.65     # below this, nothing relevant was found -> refuse (tuned: in-scope >= 0.70, out-of-scope <= 0.62)
RELATIVE_MARGIN = 0.05    # only chunks within this distance of the best score go to the LLM (keeps context focused)

REFUSAL = "This information is not available in the provided circulars."

# Strict grounding prompt (case study, Hint 2). The system part sets the rules; the user part carries context + question.
SYSTEM_PROMPT = (
    "You are an NIC administrative assistant. Answer the question using ONLY the provided context below. "
    f"If the answer is not in the context, reply with: '{REFUSAL}' Do not guess or assume. "
    "Answer in one or two complete sentences and include the exact figures, limits or time periods from the context."
)
USER_TEMPLATE = """Context:
{context}

Question: {question}"""
PROMPT_TEMPLATE = SYSTEM_PROMPT + "\n" + USER_TEMPLATE   # full prompt, for display

# Headings such as "Rule 154: ..." or "Section 2.4: ..." mark citable units.
HEADING_RE = re.compile(
    r"^\s*((?:Rule|Section|Clause|Para(?:graph)?|Article|Chapter)\s+[\dA-Za-z.()-]+)\s*[:\-.]\s*(.*)$",
    re.IGNORECASE | re.MULTILINE,
)


# --------------------------------------------------------------------------
# Ollama helpers (plain REST, so only `requests` is needed)
# --------------------------------------------------------------------------
def ollama_is_running(url: str = OLLAMA_URL) -> bool:
    try:
        return requests.get(url, timeout=3).ok
    except requests.RequestException:
        return False


def embed(texts: list[str], model: str = EMBED_MODEL, url: str = OLLAMA_URL) -> np.ndarray:
    """Return L2-normalised embeddings, shape (len(texts), dim)."""
    resp = requests.post(f"{url}/api/embed", json={"model": model, "input": texts}, timeout=300)
    resp.raise_for_status()
    vecs = np.asarray(resp.json()["embeddings"], dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.clip(norms, 1e-12, None)


def generate(system: str, user: str, model: str = LLM_MODEL, url: str = OLLAMA_URL) -> str:
    resp = requests.post(
        f"{url}/api/chat",
        json={
            "model": model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "stream": False,
            # temperature 0 = deterministic, least prone to invention
            "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 256},
        },
        timeout=600,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()


# --------------------------------------------------------------------------
# 1. Document ingestion
# --------------------------------------------------------------------------
@dataclass
class Document:
    source: str   # file name
    title: str    # first non-empty lines of the file
    text: str


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Install pypdf to ingest PDF files:  pip install pypdf") from exc
    return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)


def load_documents(folder: Path = DATA_DIR) -> list[Document]:
    docs = []
    for path in sorted(Path(folder).iterdir()):
        suffix = path.suffix.lower()
        if suffix in (".txt", ".md"):
            text = path.read_text(encoding="utf-8")
        elif suffix == ".pdf":
            text = _read_pdf(path)
        else:
            continue
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        # Title = header lines that appear before the first rule/section heading.
        title_lines = []
        for ln in lines:
            if HEADING_RE.match(ln):
                break
            title_lines.append(ln)
        title = " | ".join(title_lines[:3]) or path.stem
        docs.append(Document(source=path.name, title=title, text=text))
    return docs


# --------------------------------------------------------------------------
# 2. Chunking
# --------------------------------------------------------------------------
@dataclass
class Chunk:
    id: str
    source: str
    doc_title: str
    citation: str      # e.g. "Rule 154" or "Section 1.1"
    heading: str       # e.g. "Purchase of Goods without Quotation"
    text: str          # chunk body as sent to the LLM
    extra: dict = field(default_factory=dict)


def _split_long(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into <= size pieces on sentence/word boundaries, with overlap."""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= size:
        return [text] if text else []
    pieces, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind(". ", start, end), text.rfind(" ", start, end))
            if cut > start + size // 2:
                end = cut + 1
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return pieces


def chunk_documents(docs: list[Document]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        matches = list(HEADING_RE.finditer(doc.text))
        sections = []
        if matches:
            for i, m in enumerate(matches):
                body_end = matches[i + 1].start() if i + 1 < len(matches) else len(doc.text)
                body = doc.text[m.end():body_end]
                sections.append((m.group(1).strip().title().replace("Gfr", "GFR"), m.group(2).strip(), body))
        else:  # unstructured document -> plain sliding-window chunks
            sections.append(("", "", doc.text))

        for citation, heading, body in sections:
            parts = _split_long(body)
            for j, part in enumerate(parts):
                label = f"{citation}: {heading}" if citation else doc.source
                if len(parts) > 1:
                    label += f" (part {j + 1}/{len(parts)})"
                text = f"[{doc.title}]\n{label}\n{part}"
                cid = hashlib.sha1(f"{doc.source}|{citation}|{j}|{part}".encode()).hexdigest()[:12]
                chunks.append(Chunk(cid, doc.source, doc.title, citation or doc.source, heading, text))
    return chunks


# --------------------------------------------------------------------------
# 3. Local vector index (NumPy matrix + JSON metadata on disk)
# --------------------------------------------------------------------------
class VectorStore:
    def __init__(self, index_dir: Path = INDEX_DIR):
        self.index_dir = Path(index_dir)
        self.vectors: np.ndarray | None = None
        self.chunks: list[Chunk] = []

    # nomic-embed-text expects task prefixes for best retrieval quality
    @staticmethod
    def _doc_prefix(texts):
        return [f"search_document: {t}" for t in texts] if "nomic" in EMBED_MODEL else texts

    @staticmethod
    def _query_prefix(text):
        return f"search_query: {text}" if "nomic" in EMBED_MODEL else text

    def build(self, chunks: list[Chunk], batch: int = 32) -> "VectorStore":
        vecs = [embed(self._doc_prefix([c.text for c in chunks[i:i + batch]]))
                for i in range(0, len(chunks), batch)]
        self.vectors = np.vstack(vecs)
        self.chunks = chunks
        self.save()
        return self

    def save(self):
        self.index_dir.mkdir(parents=True, exist_ok=True)
        np.save(self.index_dir / "embeddings.npy", self.vectors)
        meta = {"embed_model": EMBED_MODEL, "chunks": [asdict(c) for c in self.chunks]}
        (self.index_dir / "chunks.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    def load(self) -> "VectorStore":
        self.vectors = np.load(self.index_dir / "embeddings.npy")
        meta = json.loads((self.index_dir / "chunks.json").read_text(encoding="utf-8"))
        self.chunks = [Chunk(**c) for c in meta["chunks"]]
        return self

    def exists(self) -> bool:
        return (self.index_dir / "embeddings.npy").exists() and (self.index_dir / "chunks.json").exists()

    def search(self, query: str, k: int = TOP_K) -> list[tuple[Chunk, float]]:
        q = embed([self._query_prefix(query)])[0]
        scores = self.vectors @ q                      # cosine similarity (vectors are normalised)
        order = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in order]


# --------------------------------------------------------------------------
# 4. RAG query chain
# --------------------------------------------------------------------------
@dataclass
class Answer:
    question: str
    answer: str
    citations: list[str]
    retrieved: list[tuple[str, float]]   # (citation, similarity) for every retrieved chunk
    refused: bool

    def __str__(self):
        src = ", ".join(self.citations) if self.citations else "none"
        return f"Q: {self.question}\nA: {self.answer}\nSources: {src}"


class PolicyAssistant:
    def __init__(self, store: VectorStore, llm_model: str = LLM_MODEL,
                 top_k: int = TOP_K, min_similarity: float = MIN_SIMILARITY):
        self.store, self.llm_model = store, llm_model
        self.top_k, self.min_similarity = top_k, min_similarity

    def ask(self, question: str) -> Answer:
        hits = self.store.search(question, self.top_k)
        retrieved = [(c.citation, round(s, 3)) for c, s in hits]
        # Guard 1: nothing in the corpus is close to the question -> refuse without asking the LLM.
        if not hits or hits[0][1] < self.min_similarity:
            return Answer(question, REFUSAL, [], retrieved, True)

        # Keep only chunks scoring close to the best match, so a small model sees a focused context.
        best = hits[0][1]
        relevant = [(c, s) for c, s in hits if s >= max(self.min_similarity, best - RELATIVE_MARGIN)]

        context = "\n\n".join(c.text for c, _ in relevant)
        text = generate(SYSTEM_PROMPT, USER_TEMPLATE.format(context=context, question=question), self.llm_model)

        # Guard 2: if the model signals the answer is missing, return the canonical refusal only.
        if re.search(r"not available in the provided circular", text, re.I):
            return Answer(question, REFUSAL, [], retrieved, True)

        # Citations: the best-matching chunk, plus any other context chunk the answer explicitly names.
        cited = [relevant[0][0]] + [c for c, _ in relevant[1:]
                                    if re.search(rf"\b{re.escape(c.citation)}\b", text, re.I)]
        missing = [c.citation for c in cited if not re.search(rf"\b{re.escape(c.citation)}\b", text, re.I)]
        if missing:
            text = f"{text.rstrip()} ({', '.join(missing)})"
        sources = [f"{c.citation} [{c.source}]" for c in cited]
        return Answer(question, text, sources, retrieved, False)


# --------------------------------------------------------------------------
# Convenience
# --------------------------------------------------------------------------
def build_index(data_dir: Path = DATA_DIR, index_dir: Path = INDEX_DIR) -> VectorStore:
    docs = load_documents(data_dir)
    chunks = chunk_documents(docs)
    return VectorStore(index_dir).build(chunks)


def get_assistant(rebuild: bool = False) -> PolicyAssistant:
    if not ollama_is_running():
        raise RuntimeError(f"Ollama is not reachable at {OLLAMA_URL}. Start it with:  ollama serve")
    store = VectorStore()
    store = build_index() if rebuild or not store.exists() else store.load()
    return PolicyAssistant(store)


def main():
    parser = argparse.ArgumentParser(description="Offline e-Office & GFR policy assistant")
    parser.add_argument("question", nargs="*", help="question to ask (omit for interactive mode)")
    parser.add_argument("--rebuild", action="store_true", help="rebuild the vector index from ./data")
    args = parser.parse_args()

    bot = get_assistant(rebuild=args.rebuild)
    if args.rebuild:
        print(f"Index built: {len(bot.store.chunks)} chunks -> {INDEX_DIR}")
    if args.question:
        print(bot.ask(" ".join(args.question)))
        return
    if args.rebuild:
        return
    print("e-Office & GFR Policy Assistant (offline). Type 'exit' to quit.")
    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"exit", "quit"}:
            break
        if q:
            a = bot.ask(q)
            print(f"Bot: {a.answer}\nSources: {', '.join(a.citations) or 'none'}")


if __name__ == "__main__":
    main()
