"""Find matching text and show where it came from."""
from langchain_chroma import Chroma

from config import BASELINE_COLLECTION, CHROMA_DIR, DOCLING_COLLECTION, TOP_K, get_embeddings

embeddings = get_embeddings()


# Open both saved search databases.
def _open_stores():
    """Open the baseline and Docling search databases."""
    return {
        name: Chroma(collection_name=col, embedding_function=embeddings, persist_directory=str(CHROMA_DIR))
        for name, col in {"baseline": BASELINE_COLLECTION, "docling": DOCLING_COLLECTION}.items()
    }


stores = _open_stores()


# Find text that answers a question.
def search(query, pipeline="docling", source_names=None, k=TOP_K):
    """Find text that matches a question."""
    vector_store = stores[pipeline]
    flt = {"source_name": {"$in": source_names}} if source_names else None
    return vector_store.similarity_search(query, k=k, filter=flt)


# Show each result with its PDF name and page number.
def format_docs(docs):
    """Format passages with source information."""
    if not docs:
        return "No matching passages were found."
    return "\n\n---\n\n".join(
        f"[Source: {d.metadata.get('file')} | page {d.metadata.get('page')} | {d.metadata.get('pipeline')}]\n{d.page_content}"
        for d in docs
    )