"""Read JCF PDFs with the Docling Pipeline and save searchable pieces."""
from docling.chunking import HybridChunker
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from langchain_chroma import Chroma
from langchain_core.documents import Document

from config import (CHROMA_DIR, DOCLING_CACHE_DIR, DOCLING_COLLECTION, EMBEDDING_MODEL,
                    RAW_DIR, SOURCE_NAMES, TOP_K, get_embeddings)

embeddings = get_embeddings()
print("embedding dimensions:", len(embeddings.embed_query("hello world")))

opts = PdfPipelineOptions()
opts.do_ocr = True
opts.do_table_structure = True
opts.table_structure_options.mode = TableFormerMode.ACCURATE
converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})

tokenizer = HuggingFaceTokenizer.from_pretrained(EMBEDDING_MODEL, max_tokens=256)
chunker = HybridChunker(tokenizer=tokenizer, repeat_table_header=True)
DOCLING_CACHE_DIR.mkdir(parents=True, exist_ok=True)


# Read one PDF and save it in small searchable pieces.
def read_pdf(pdf_name, source_name):
    """Read one PDF and save small searchable pieces."""
    doc = converter.convert(str(RAW_DIR / pdf_name)).document
    (DOCLING_CACHE_DIR / f"{source_name}.md").write_text(doc.export_to_markdown(), encoding="utf-8")
    chunks = []
    for c in chunker.chunk(dl_doc=doc):
        pages = sorted({prov.page_no for item in c.meta.doc_items for prov in item.prov})
        chunks.append(Document(page_content=chunker.contextualize(chunk=c),
                               metadata={"source_name": source_name, "file": pdf_name,
                                         "page": pages[0] if pages else 0, "pipeline": "docling"}))
    print(f"converted {pdf_name:28s} tables={len(doc.tables):2d} chunks={len(chunks)}")
    return chunks


# convert all JCF PDFs.
def read_pdfs():
    """Convert every configured JCF PDF."""
    all_chunks = []
    for pdf_name, source_name in SOURCE_NAMES.items():
        all_chunks.extend(read_pdf(pdf_name, source_name))
    return all_chunks


chunks = read_pdfs()
print(f"total chunks: {len(chunks)}")

vector_store = Chroma(collection_name=DOCLING_COLLECTION,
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