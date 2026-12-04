"""List the test questions and the facts each answer should include."""
import json
import re
import sys
import time

import pandas as pd
from langchain.chat_models import init_chat_model

from config import RESULTS_DIR, SUBAGENT_MODEL, TOP_K
from retrievers import format_docs, search


WITH_LLM = "--with-llm" in sys.argv
PIPELINES = ["baseline", "docling"]


# List the test questions and their expected answers.
def get_queries():
    """Return the benchmark questions and expected facts."""
    return [
        {"id": "Q1_tabular_fines",
         "query": "What is the fine amount and demerit point penalty for exceeding the speed limit in a school safety "
                  "zone by 33-49 km/h under Section 76(4), and how does it compare to driving without a seatbelt under "
                  "Section 72(4)?",
         "expected": ["20,000", "6", "2,000", "2"], "primary": "20,000"},
        {"id": "Q2_divisional_stats",
         "query": "Compare the 2025 and 2026 murder counts for St. James versus Westmoreland division. Which division "
                  "recorded an increase and by what percentage?",
         "expected": ["46", "54", "17.4", "33", "23", "-30.3"], "primary": "17.4"},
        {"id": "Q3_wanted_registry",
         "query": "List all individuals currently listed as wanted for Murder in the JCF registry, and state the official "
                  "emergency tip line numbers provided for citizen reporting.",
         "expected": ["DAVE EDWARDS", "Derrick Johnson", "Raheem Brown", "Jermaine Richards", "CHRISTOPHER COMRIE",
                      "DERRICK SHAW", "SAMUEL BROWN", "119", "311", "876-838-3589"], "primary": "876-838-3589"},
        {"id": "Q4_historical_murders",
         "query": "What was the national murder total in Jamaica for the years 1980, 2005, and 2024 based on the JCF "
                  "historical murder counts PDF?",
         "expected": ["889.00", "1,674.00", "1,147.00"], "primary": "1,674.00"},
        {"id": "Q5_multi_row_section",
         "query": "What is the fine for operating a motor vehicle without a driver's licence under Section 20(4)?",
         "expected": ["40,000", "14"], "primary": "40,000"},
        {"id": "Q6_page_break_row",
         "query": "What is the fine for failing to bring a motor vehicle to a full stop where no traffic sign is posted?",
         "expected": ["10,000", "54(4)(a)(ii)"], "primary": "54(4)(a)(ii)"},
        {"id": "Q7_ocr_only_fact",
         "query": "What alias is Dave Edwards otherwise called and which areas does he frequent?",
         "expected": ["DARKNESS", "Mountain View"], "primary": "DARKNESS"},
        {"id": "Q8_column_mapping",
         "query": "How many break-ins were recorded in St. Mary in 2025 and 2026?",
         "expected": ["26", "47", "80.8"], "primary": "80.8"},
    ]


QUERIES = get_queries()

ANSWER_PROMPT = """Answer using only the text below. If the text does not give the answer, say "NOT FOUND".
Keep the exact numbers and names.

Text:
{context}

Question: {question}"""


# Make text easier to compare.
def norm(text):
    """Make text easier to compare. Example: 'Fine' becomes 'fine'."""
    return re.sub(r"\s+", " ", text).lower()


# Check whether a required fact appears in the text.
def contains(text, fact):
    """Check whether a fact is present. Example: find '81' in the text."""
    if re.fullmatch(r"[-\d.,]+", fact):
        return re.search(rf"(?<![\d.,]){re.escape(fact)}(?![\d,]|\.\d)", text) is not None
    return norm(fact) in norm(text)


# Prepare the tool that writes the answers.
def get_llm():
    """Prepare the tool that writes the answers. Example: answer from the found text only."""
    return init_chat_model(SUBAGENT_MODEL, temperature=0)


# Search one method and check one test question.
def evaluate(q, pipeline, llm):
    """Test one question, such as 'How old is Oswald Golding?'"""
    t0 = time.perf_counter()
    docs = search(q["query"], pipeline, k=TOP_K)
    latency = (time.perf_counter() - t0) * 1000
    joined = "\n".join(d.page_content for d in docs)
    found = [f for f in q["expected"] if contains(joined, f)]
    first = next((i + 1 for i, d in enumerate(docs) if contains(d.page_content, q["primary"])), None)
    row = {"query_id": q["id"], "pipeline": pipeline,
           "keyword_recall": round(len(found) / len(q["expected"]), 2),
           "missing_facts": "; ".join(f for f in q["expected"] if f not in found),
           "first_hit_rank": first, "latency_ms": round(latency, 1)}
    if llm is not None:
        answer = llm.invoke(ANSWER_PROMPT.format(context=format_docs(docs), question=q["query"])).content
        row["answer_correct"] = round(sum(contains(answer, f) for f in q["expected"])
                                       / len(q["expected"]), 2)
        row["answer"] = answer.strip()
        time.sleep(2)
    return row, docs


llm = get_llm() if WITH_LLM else None
rows, contexts = [], {}
for q in QUERIES:
    for p in PIPELINES:
        row, docs = evaluate(q, p, llm)
        rows.append(row)
        contexts[f"{q['id']}::{p}"] = [{"meta": d.metadata, "text": d.page_content} for d in docs]
        print(f"{q['id']:24s} {p:9s} recall={row['keyword_recall']:.2f} first_hit={row['first_hit_rank']}")

df = pd.DataFrame(rows)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
df.to_csv(RESULTS_DIR / "benchmark_results.csv", index=False)
(RESULTS_DIR / "benchmark_contexts.json").write_text(json.dumps(contexts, indent=2, default=str))

metrics = ["keyword_recall", "first_hit_rank", "latency_ms"] + (["answer_correct"] if WITH_LLM else [])
summary = df.groupby("pipeline")[metrics].mean().round(2)
per_query = df.pivot(index="query_id", columns="pipeline", values="keyword_recall")
md = ("# Benchmark summary\n\n## Mean per pipeline\n\n" + summary.to_markdown() +
      "\n\n## keyword_recall per query\n\n" + per_query.to_markdown() + "\n")
(RESULTS_DIR / "benchmark_summary.md").write_text(md)
print("\n" + md)