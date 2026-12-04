"""Folder locations and settings used by the project."""
from pathlib import Path
import os

from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
CHROMA_DIR = ROOT / "chroma_db"
RESULTS_DIR = ROOT / "results"
DOCLING_CACHE_DIR = ROOT / "data" / "docling_md"

BASELINE_COLLECTION = "jcf_baseline"
DOCLING_COLLECTION = "jcf_docling"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 5

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
SUPERVISOR_MODEL = os.getenv("SUPERVISOR_MODEL", "groq:openai/gpt-oss-120b")
SUBAGENT_MODEL = os.getenv("SUBAGENT_MODEL", "groq:openai/gpt-oss-20b")
SUMMARY_MODEL = os.getenv("SUMMARY_MODEL", "groq:openai/gpt-oss-20b")

SOURCE_NAMES = {
    "JCF-Fines.pdf": "traffic_fines",
    "JCF-Murder-Stats.pdf": "division_crime_stats",
    "JCF-Murder-Counts.pdf": "murder_counts",
    "JCF-Wanted_Persons.pdf": "wanted_persons",
    "JCF-Missing_Persons.pdf": "missing_persons",
}

TRAFFIC_DEPT_EMAIL = os.getenv("TRAFFIC_DEPT_EMAIL", "traffic.department@jcf.example")


#  Prepare the tool that turns text into numbers. 
def get_embeddings():
    """Prepare the text search model."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)