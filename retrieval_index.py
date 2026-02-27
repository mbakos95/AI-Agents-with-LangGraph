#!/usr/bin/env python3
"""
retrieval_index.py

Chroma-based retrieval backend for the grounded agent.
Indexes three sources (all PDFs, per user paths):
  - ISLP_website.pdf  -> book_id: ISLP_website (short: ISLP)
  - RLbook2020.pdf    -> book_id: RLbook2020 (short: RL2e)
  - UnderstandingDeepLearning_*.pdf -> book_id: UnderstandingDeepLearning (short: UDL)

Provides a RetrievalIndex with:
    - search(book_id, query, k) -> List[dict]
    - fetch(book_id, locator)   -> dict

Persistent artifacts:
  index/chroma/       (Chroma vector DB)
  index/locators.json (sidecar: locator -> chunk metadata & text)

Dependencies:
  pip install langchain langchain-openai langchain-community chromadb pypdf python-dotenv httpx
"""

import os
import json
from typing import Any, Dict, List, Optional

import httpx
from dotenv import load_dotenv
from pypdf import PdfReader

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# -----------------------------
# Load environment & constants
# -----------------------------
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY is not set in environment or .env")

# Corporate proxy workaround (disable SSL verification in httpx client)
HTTPX_CLIENT = httpx.Client(verify=False)

# User-provided absolute paths (Windows) — adjust if needed
PDF_PATHS: Dict[str, str] = {
    "ISLP_website": r"C:\\Users\\FJ423JP\\OneDrive - EY\\Desktop\\AI agent\\AI-Agents-with-LangGraph\\data\\ISLP_website.pdf",
    "RLbook2020": r"C:\\Users\\FJ423JP\\OneDrive - EY\\Desktop\\AI agent\\AI-Agents-with-LangGraph\\data\\RLbook2020.pdf",
    "UnderstandingDeepLearning": r"C:\\Users\\FJ423JP\\OneDrive - EY\\Desktop\\AI agent\\AI-Agents-with-LangGraph\\data\\UnderstandingDeepLearning_02_09_26_C.pdf",
}

SHORT = {
    "ISLP_website": "ISLP",
    "RLbook2020": "RL2e",
    "UnderstandingDeepLearning": "UDL",
}

INDEX_DIR = os.getenv("RETRIEVAL_INDEX_DIR", "index")
CHROMA_DIR = os.path.join(INDEX_DIR, "chroma")
LOCATORS_JSON = os.path.join(INDEX_DIR, "locators.json")
COLLECTION_NAME = os.getenv("RETRIEVAL_COLLECTION", "ai_books")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")

# Chunking hyperparameters
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1200))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))
 

def _ensure_dirs():
    os.makedirs(INDEX_DIR, exist_ok=True)
    os.makedirs(CHROMA_DIR, exist_ok=True)


def _read_pdf_pages(path: str) -> List[Dict[str, Any]]:
    """Read a PDF and return list of {page_num, text}. Pages are 1-indexed."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"PDF not found: {path}")
    reader = PdfReader(path)
    pages: List[Dict[str, Any]] = []
    for i, page in enumerate(reader.pages):
        try:
            txt = page.extract_text() or ""
        except Exception:
            txt = ""
        pages.append({"page": i + 1, "text": txt})
    return pages

 
def _build_documents() -> (List[Document], Dict[str, Dict[str, Any]]):
    """Create LangChain Documents + a locator sidecar map.
    Returns (docs, locators_map)
    locators_map: locator -> { book_id, short, page, chunk_index, citation, text }
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, separators=["\n\n", "\n", " ", ""],
    )

    docs: List[Document] = []
    locator_map: Dict[str, Dict[str, Any]] = {}

    for book_id, path in PDF_PATHS.items():
        short = SHORT.get(book_id, book_id)
        pages = _read_pdf_pages(path)
        for p in pages:
            page_num = p["page"]
            text = (p["text"] or "").strip()
            if not text:
                continue
            chunks = text_splitter.split_text(text)
            for ci, chunk in enumerate(chunks):
                locator = f"{short}:p{page_num}:c{ci}"
                citation = f"{short} p. {page_num}"
                meta = {
                    "book_id": book_id,
                    "short": short,
                    "page": page_num,
                    "chunk_index": ci,
                    "locator": locator,
                    "citation": citation,
                }
                docs.append(Document(page_content=chunk, metadata=meta))
                locator_map[locator] = {
                    "book_id": book_id,
                    "short": short,
                    "page": page_num,
                    "chunk_index": ci,
                    "locator": locator,
                    "citation": citation,
                    "text": chunk,
                }
    return docs, locator_map


def _get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        api_key=OPENAI_API_KEY,
        model=EMBED_MODEL,
        # pass httpx client with SSL verify disabled
        http_client=HTTPX_CLIENT,
    )


def _load_vectorstore(embeddings: OpenAIEmbeddings) -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )


def _index_exists() -> bool:
    # simple check: chroma directory and locators.json both present and non-empty
    if not os.path.isdir(CHROMA_DIR):
        return False
    if not os.path.exists(LOCATORS_JSON):
        return False
    try:
        st = os.stat(LOCATORS_JSON)
        if st.st_size <= 2:
            return False
    except Exception:
        return False
    return True


def build_or_load_index(force_rebuild: bool = False) -> None:
    """Build the index if missing or force_rebuild=True; otherwise do nothing."""
    _ensure_dirs()
    embeddings = _get_embeddings()

    if not force_rebuild and _index_exists():
        # nothing to do
        return

    # Build documents and locator sidecar
    docs, locator_map = _build_documents()

    # Recreate vectorstore
    # If exists and force_rebuild=True, we can just re-create by writing fresh
    vs = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR,
    )
    vs.persist()

    # Write sidecar locators
    with open(LOCATORS_JSON, "w", encoding="utf-8") as f:
        json.dump(locator_map, f, ensure_ascii=False)


class RetrievalIndex:
    """Public API used by the agent tools."""

    def __init__(self):
        build_or_load_index(force_rebuild=False)
        self._embeddings = _get_embeddings()
        self._vs = _load_vectorstore(self._embeddings)
        self._locator_map = self._load_locator_map()

    def _load_locator_map(self) -> Dict[str, Dict[str, Any]]:
        with open(LOCATORS_JSON, "r", encoding="utf-8") as f:
            return json.load(f)

    def search(self, book_id: str, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """Return top-k hits for a given book_id and query.
        Each hit includes: locator, book_id, page, snippet, citation
        """
        # Use Chroma similarity_search with a metadata filter
        # Note: LangChain's Chroma wrapper accepts `filter` dict.
        docs = self._vs.similarity_search(query, k=k, filter={"book_id": book_id})
        hits: List[Dict[str, Any]] = []
        for d in docs:
            meta = d.metadata or {}
            snippet = d.page_content[:240].replace("\n", " ")
            hits.append({
                "book_id": meta.get("book_id"),
                "short": meta.get("short"),
                "page": meta.get("page"),
                "chunk_index": meta.get("chunk_index"),
                "locator": meta.get("locator"),
                "citation": meta.get("citation"),
                "snippet": snippet,
            })
        return hits

    def fetch(self, book_id: str, locator: str) -> Dict[str, Any]:
        """Return the exact chunk for a locator.
        Output: { book_id, locator, page_start, page_end, text, citation }
        (page_start==page_end for PDFs)
        """
        entry = self._locator_map.get(locator)
        if not entry:
            return {"error": f"Locator not found: {locator}"}
        if entry.get("book_id") != book_id:
            return {"error": f"Locator {locator} does not belong to book_id {book_id}"}
        return {
            "book_id": entry["book_id"],
            "locator": locator,
            "chapter": None,
            "page_start": entry["page"],
            "page_end": entry["page"],
            "text": entry["text"],
            "citation": entry["citation"],
        }


# Create a module-level instance that the agent can import
YOUR_RETRIEVAL_INDEX = RetrievalIndex()

if __name__ == "__main__":
    # Simple manual test
    print("Retrieval index ready. Try a sample search…")
    idx = YOUR_RETRIEVAL_INDEX
    sample = idx.search("RLbook2020", "Q-learning update rule", k=3)
    for i, h in enumerate(sample, 1):
        print(f"[{i}] {h['short']} p.{h['page']} :: {h['snippet']} … ({h['locator']})")
    if sample:
        first = sample[0]
        print("\nFetching first hit:")
        print(idx.fetch(first["book_id"], first["locator"]))
