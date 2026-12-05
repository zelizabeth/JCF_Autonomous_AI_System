#tools.py

"""
Tool groups
    READ-ONLY: No human approval required
    ACTIONS: high-risk, Human-in-the-Loop (HITL) -> notify_email, issue_traffic_notice, log_sighting_report
"""

#-------------------------------------------------------------- IMPORTS ------------------------------------------------------------------
import json
import os
import uuid
from datetime import datetime
import pandas as pd
from langchain.tools import tool

from config import PROCESSED_DIR, RESULTS_DIR, TRAFFIC_DEPT_EMAIL
from retrievers import format_docs, search

AGENT_RAG_PIPELINE = os.getenv("AGENT_RAG_PIPELINE", "docling")  # which collection the agent uses

#------------------------------------------------------------- HELPER FUNCTIONS -------------------------------------------------------------
FINES = pd.read_csv(PROCESSED_DIR / "fines.csv") #loads the fines.csv file into a pandas DataFrame
DIVISIONS = pd.read_csv(PROCESSED_DIR / "division_crime_2025_2026.csv") #loads the division_crime_2025_2026.csv file into a pandas DataFrame

def words(text: str) -> list[str]:
    """Split text into words, converting to lowercase and trimming punctuation.
    EXAMPLES:
        'Licence/Permit' -> ['licence', 'permit']
        'Stop-Sign' -> ['stop', 'sign']."""
    text = text.lower().replace("/", " ").replace("-", " ")
    return [w.strip(".,;:()'\"?!’") for w in text.split()]


def rows_for_section(section: str) -> pd.DataFrame:
    """All offences under one section code. 'Section 76(4)', 'section 76 (4)' and '76(4)'
    all match, because both sides are cleaned by converting to lowercase, drop the words
    'section'/'regulation', drop spaces."""
    wanted = section.lower().replace("section", "").replace("regulation", "").replace(" ", "")
    codes = (FINES["section"].str.lower().str.replace("section", "").str.replace("regulation", "").str.replace(" ", ""))
    hits = FINES[codes == wanted]
    if hits.empty:
        raise ValueError(
            f"No offence is listed under '{section}' in the JCF fine schedule. "
            "Use a code like 'Section 76(4)', '52(2)(a)' or 'Regulation 180(2)'.")
    return hits


def row_text(r) -> str: #Gives a formatted string representation of a row in the fines Dataframe.
    return (f"CONS# {r.cons}: {r.description} | Fine: ${r.fine_jmd:,} JMD | "
            f"Demerit points: {r.points} | {r.section}") 

#------------------------------------------------------------- TRAFFIC FINES TOOLS (READ-ONLY) -------------------------------------------------------------
@tool
def lookup_fine_by_section(section: str) -> str:
    """
    Look up EXACT fine amounts and demerit points in the JCF traffic fine schedule
    by legal section code. 
    
    Example: 
        'Section 76(4)', '72(4)', 'Regulation 180(2)'.

    One section can include SEVERAL offences therefore read every row and choose the one with the 
    description that best matches the user's situation.
    """
    hits = rows_for_section(section)
    return f"{len(hits)} offence(s) under {section}:\n" + "\n".join(row_text(r) for r in hits.itertuples())


@tool
def find_fines_by_keywords(keywords: str) -> str:
    """
    Find offences in the JCF fine schedule whose description contains the given
    keywords. Use when the user describes the offence instead of giving a section code.
    
    Example: 'seatbelt', 'pedestrian crossing yield', 'certificate of fitness'
    """
    keyword_list = [w for w in words(keywords) if len(w) > 2]   # drop words 2 letters or shorter (e.g. 'in', 'on', 'at', 'to')
    score = FINES["description"].str.lower().apply(lambda d: sum(w in d for w in keyword_list))
    hits = FINES[score > 0].assign(score=score[score > 0]).sort_values("score", ascending=False).head(8)
    if hits.empty:
        return f"No offence description matches '{keywords}'. Try different words or a section code."
    return "\n".join(row_text(r) for r in hits.itertuples())


@tool
def calculate_total_fine(cons_numbers: list[int]) -> str:
    """
    Add up the fines and demerit points for a list of offences, identified by their
    CONS# numbers. Get the CONS# numbers from lookup_fine_by_section or find_fines_by_keywords first.

    Example: 
        [20, 15] -> "TOTAL FINE: $X JMD | TOTAL DEMERIT POINTS: Y"
    """
    df = FINES.set_index("cons")
    missing = [c for c in cons_numbers if c not in df.index]
    if missing:
        raise ValueError(f"Unknown CONS# number(s): {missing}. Valid range is 1-{df.index.max()}.")
    rows = df.loc[cons_numbers]
    lines = [f"- CONS# {c}: {r.description} = ${r.fine_jmd:,} ({r.points} pts)" for c, r in rows.iterrows()]
    return "\n".join(lines) + (f"\nTOTAL FINE: ${int(rows.fine_jmd.sum()):,} JMD | "
                                f"TOTAL DEMERIT POINTS: {int(rows.points.sum())}")


@tool
def search_traffic_fine_documents(query: str) -> str:
    """
    Semantic search over the JCF traffic fine schedule PDF. Use for open
    questions, when find_fines_by_keywords finds nothing because the user's words differ from the
    schedule's wording, or to double-check a structured lookup. Returns passages with citations.
    
    Example: "What is the penalty for texting while driving?"
    """
    return format_docs(search(query, AGENT_RAG_PIPELINE, ["traffic_fines"]))

#------------------------------------------------------------- CRIME STATISTICS TOOLS (READ-ONLY) -------------------------------------------------------------

CRIMES = ["murder", "shooting", "rape", "robbery", "break_in", "total"]

@tool
def get_division_crime_stats(division: str) -> str:
    """
    Returns the crime statistics (robberies, shootings, murders etc.) for a specific police division, 
    comparing 2025 and 2026 data.

    Example: 
        'St. James',
        'Westmoreland', 
        'St. Andrew North', 
        'Grand Total' (national).
    """
    def clean(name: str) -> str:                                 
        parts = name.lower().replace(".", " ").split()
        return " ".join("st" if w == "saint" else w for w in parts)

    names = DIVISIONS["division"].map(clean)
    hit = DIVISIONS[names == clean(division)]                            # 1st try: exact name
    if hit.empty:
        hit = DIVISIONS[names.str.contains(clean(division), regex=False)]   # 2nd try: part of a name
    if hit.empty:
        raise ValueError(f"Unknown division '{division}'. Valid divisions: {', '.join(DIVISIONS.division)}")  # 3rd try: no match
    if len(hit) > 1:
        raise ValueError(f"'{division}' matches several divisions: {', '.join(hit.division)}. "   # 4th try: multiple matches
                        "Ask which one, or look each one up.")
    r = hit.iloc[0]
    out = [f"Division: {r.division}"]
    for c in CRIMES:
        out.append(f"{c}: 2025={r[c + '_2025']}, 2026={r[c + '_2026']}, "
                    f"change={r[c + '_change']:+d} ({r[c + '_pct']:+.1f}%)")
    out.append(f"persons_injured: 2025={r.persons_injured_2025}, 2026={r.persons_injured_2026}")
    return "\n".join(out)


@tool
def rank_divisions_by_change(crime: str = "total", ascending: bool = True, top_n: int = 5) -> str:
    """
    Rank police divisions by percentage change from 2025 to 2026 for one crime type.
    The national 'Grand Total' row is not included in the ranking.
    
    Args:
        crime: one of murder, shooting, rape, robbery, break_in, total.
        ascending=True puts the biggest decreases first; False puts the biggest increases first.
    
    Examples:
        "Which divisions cut robberies the most?"     -> crime="robbery", ascending=True
        "Where did shootings rise the most?"          -> crime="shooting", ascending=False
    """
    crime = crime.lower().replace("-", "_").replace(" ", "_")
    if crime not in CRIMES:
        raise ValueError(f"crime must be one of {CRIMES}, got '{crime}'")
    df = DIVISIONS[DIVISIONS.division != "Grand Total"].sort_values(f"{crime}_pct", ascending=ascending).head(top_n)
    return "\n".join(f"{i}. {r.division}: {r[crime + '_2025']} -> {r[crime + '_2026']} ({r[crime + '_pct']:+.1f}%)"
                        for i, (_, r) in enumerate(df.iterrows(), 1))


@tool
def get_national_murder_counts(years: list[int]) -> str:
    """
    Return Jamaica's national murder total for the given years from the JCF
    historical murder counts (1962-2025).

    Example:
        "How many murders were there in 1990 and 2010?"  -> years=[1990, 2010]
    """
    df = pd.read_csv(PROCESSED_DIR / "murder_counts.csv").set_index("year")   # only this tool uses this table
    out = []
    for y in years:
        out.append(f"{y}: {int(df.loc[y, 'murders']):,} murders" if y in df.index
                    else f"{y}: not in the JCF historical series (covers {df.index.min()}-{df.index.max()})")
    return "\n".join(out)


@tool
def search_crime_statistics_documents(query: str) -> str:
    """
    Semantic search over the JCF divisional crime statistics and historical murder
    count PDFs. Returns passages with citations.
    
    Example: "Which crime categories does the JCF divisional table report?"    
    """
    return format_docs(search(query, AGENT_RAG_PIPELINE, ["division_crime_stats", "murder_counts"]))

#-------------------------------------------------------------  WANTED & MISSING PERSONS TOOL (SUPERVISOR) -------------------------------------------------------------
@tool
def search_wanted_and_missing_registry(query: str) -> str:
    """
    Semantic search over the JCF Wanted Persons and Missing Persons alerts, including
    text read by OCR from the posters (aliases, areas they frequent, last-seen details)
    and the official tip-line numbers. Returns passages with citations.

    Example:
        "Is Oswald Golding listed as missing, and how old is he?"
    """
    return format_docs(search(query, AGENT_RAG_PIPELINE, ["wanted_persons", "missing_persons"], k=8))


#------------------------------------------------------------- ACTION TOOLS (REQUIRES HUMAN APPROVAL) -------------------------------------------------------------
ACTIONS_LOG = RESULTS_DIR / "actions_log.jsonl"


def log_action(kind: str, payload: dict) -> str:
    """
    Simulates carrying out an action by adding one line to results/actions_log.jsonl.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ref = f"{kind.upper()}-{uuid.uuid4().hex[:8].upper()}"
    with open(ACTIONS_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps({"ref": ref, "kind": kind, "time": datetime.now().isoformat(), **payload}) + "\n")
    return ref


@tool
def issue_traffic_notice(section: str, offence_description: str, location: str = "Not specified",
    driver_name: str = "Unidentified driver") -> str:
    """
    HIGH-RISK: issue an OFFICIAL traffic violation notice. A human officer must approve it first.
    Only use this when the user asks for a notice to be issued.

    Args:
        section: the legal section code,
        offence_description: the offence, worded as in the fine schedule.
        location: where the offence happened if specified.
        driver_name: the driver's name, if known.

    Example:
        section='Section 76(4)', 
        offence_description='Exceeding the speed limit', 
        location='Half Way Tree'
    """
    hits = rows_for_section(section)
    offence_words = set(words(offence_description))
    best = max(hits.itertuples(), key=lambda r: len(offence_words & set(words(r.description))))
    ref = log_action("notice", {"driver_name": driver_name, "section": best.section, "offence": best.description,
                                    "fine_jmd": int(best.fine_jmd), "points": int(best.points), "location": location})
    return (f"Notice issued ({ref}): {best.description} ({best.section}) at {location}. "
            f"Fine ${best.fine_jmd:,} JMD, {best.points} demerit points.")


@tool
def notify_email(subject: str, body: str, to: str = TRAFFIC_DEPT_EMAIL) -> str:
    """
    HIGH-RISK: send an email notification. Requires human approval. 
    Sends to the traffic department unless another address is given.
    
    Example:
        subject='Notice issued at Half Way Tree', 
        body='A speeding notice was issued under Section 76(4).'
    """
    ref = log_action("email", {"to": to, "subject": subject, "body": body})
    return f"Email {ref} sent to {to} with subject '{subject}'."


@tool
def log_sighting_report(suspect_name: str, location: str, details: str = "", anonymous: bool = True) -> str:
    """
    HIGH-RISK: log an official sighting report for a WANTED suspect. Requires human approval.
    location should be the police precinct/division or place of the sighting. 
    Check the registry first so the name matches a listed wanted person.
    
    Args:
        suspect_name: the name as it appears in the wanted registry.
        location: the place, police division or precinct where they were seen.
        details: what was seen (clothing, vehicle, time).
        anonymous: True unless the reporter wants to be named.
    
    Example:
        suspect_name='John Doe', 
        location='Spanish Town', 
        details='Sighted near the mall.'
    """
    ref = log_action("sighting", {"suspect_name": suspect_name, "location": location,
                                    "details": details, "anonymous": anonymous})
    return f"Sighting report {ref} logged for {suspect_name} at {location} (anonymous={anonymous})."


TRAFFIC_TOOLS = [lookup_fine_by_section, find_fines_by_keywords, calculate_total_fine, search_traffic_fine_documents]
CRIME_TOOLS = [get_division_crime_stats, rank_divisions_by_change, get_national_murder_counts, search_crime_statistics_documents]
ACTION_TOOLS = [issue_traffic_notice, notify_email, log_sighting_report]