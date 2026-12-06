"""Read JCF PDFs with the Baseline pipeline and save their text for searching."""
from io import BytesIO

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from PIL import Image
from pypdf import PdfReader
from rapidocr import RapidOCR

from config import (BASELINE_COLLECTION, CHROMA_DIR, CHUNK_OVERLAP, CHUNK_SIZE,
                    RAW_DIR, SOURCE_NAMES, TOP_K, get_embeddings)

embeddings = get_embeddings()
print("embedding dimensions:", len(embeddings.embed_query("hello world")))


# Read one PDF and copy text found in its pages or pictures/images.
def read_pdf(pdf_name, source_name):
    """Read one PDF and copy text found in its pages or images."""
    loader = PdfReader(str(RAW_DIR / pdf_name))
    ocr = RapidOCR()
    pages = []
    for i, page in enumerate(loader.pages):
        text = page.extract_text() or ""
        for img in page.images:
            result = ocr(Image.open(BytesIO(img.data)))
            if result and result.txts:
                text += "\n" + "\n".join(result.txts)
        p = Document(page_content=text, metadata={"page": i})
        p.metadata = {"source_name": source_name, "file": pdf_name,
                      "page": int(p.metadata.get("page", 0)) + 1, "pipeline": "baseline"}
        pages.append(p)
    return pages


# Read all JCF PDFs.
def read_pdfs():
    """Read every configured JCF PDF."""
    docs = []
    for pdf_name, source_name in SOURCE_NAMES.items():
        docs.extend(read_pdf(pdf_name, source_name))
    return docs


docs = read_pdfs()

splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
chunks = splitter.split_documents(docs)
print(f"{len(docs)} pages -> {len(chunks)} chunks")

vector_store = Chroma(collection_name=BASELINE_COLLECTION,
                      embedding_function=embeddings,
                      persist_directory=str(CHROMA_DIR))
vector_store.reset_collection()
vector_store.add_documents(chunks)

retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})
results = retriever.invoke("What is the fine for driving without a licence?")
for doc in results:
    print(doc.page_content[:300])
    print(doc.metadata)
    print("_" * 50)