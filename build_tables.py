"""Turn JCF PDF tables into simple CSV files."""
import re

import pandas as pd
import pdfplumber

from config import PROCESSED_DIR, RAW_DIR


PAGE_BREAK_ROWS = [
    {"cons": 44, "description": "Failing To Bring Motor Vehicle To A Full Stop Where No Traffic Sign is Posted Or Constable is Assigned",
     "fine_jmd": 10000, "points": 0, "mca": "N", "section": "Section 54(4)(a)(ii)"},
    {"cons": 90, "description": "Not Parked With Near Side Closed To The Left As Possible When Not In Motion",
     "fine_jmd": 5000, "points": 0, "mca": "N", "section": "Section 89(4)"},
    {"cons": 124, "description": "Selling, distributing or using a photographic image or video captured by an electronic enforcement device other than for the prosecution of a Part IV offence",
     "fine_jmd": 50000, "points": 0, "mca": "N", "section": "Regulation 242(4)"},
]

MERGED_ROW_DESCRIPTIONS = {
    18: "Driver Failing to Cause Passenger To Wear Seatbelt",
    19: "Driver Not Ensuring Pillion Wears Helmet",
    32: "Exceeding Speed Limit In Construction Zone;16-32 Kilometers Per Hour",
    33: "Exceeding Speed Limit In Construction Zone;50 Or More Kilometers Per Hour",
    94: "Obstructing Traffic",
    95: "Operating a driving school without being licensed",
}

SECTION_FIXES = {57: "Regulation 281(3)", 58: "Regulation 294(2)", 59: "Section 57(5)(a)"}


# Change money, such as '$20,000', into a plain number.
def _money(text: str) -> int:
    """Change money to a plain number. Example: '$20,000' becomes 20000."""
    return int(re.sub(r"[^\d]", "", text))


# Make each law section look the same.
def normalise_section(text: str) -> str:
    """Make law sections look the same. Example: 'Section (77)' becomes 'Section 77'."""
    text = re.sub(r"\s+", " ", text.strip())
    text = re.sub(r"Section \((\d+)\)", r"Section \1", text)
    text = re.sub(r"\)\s+\(", ")(", text)
    return text


# Create the traffic fine list.
def build_fines() -> pd.DataFrame:
    """Makes the traffic fine list. Example: offence 44 and its $10,000 fine."""
    rows = []
    with pdfplumber.open(RAW_DIR / "JCF-Fines.pdf") as pdf:
        for page in pdf.pages:
            for table in page.extract_tables():
                for r in table:
                    if not r or not r[0] or not str(r[0]).strip().isdigit():
                        continue
                    if not r[2] or "$" not in str(r[2]):
                        continue
                    fines = str(r[2]).split("\n")
                    points = str(r[3]).split("\n")
                    sections = str(r[5] or "").split("\n")
                    for i in range(len(fines)):
                        cons = int(r[0]) + i
                        rows.append({
                            "cons": cons,
                            "description": MERGED_ROW_DESCRIPTIONS.get(cons, " ".join(str(r[1]).split())),
                            "fine_jmd": _money(fines[i]),
                            "points": int(points[i]),
                            "mca": str(r[4]).strip().upper(),
                            "section": SECTION_FIXES.get(cons) or normalise_section(sections[i]),
                        })
    df = pd.DataFrame(rows + PAGE_BREAK_ROWS).sort_values("cons").reset_index(drop=True)
    return df


# Create the crime list for each area.
def build_division_stats() -> pd.DataFrame:
    """Make the area crime list. Example: St. James and Westmoreland."""
    with pdfplumber.open(RAW_DIR / "JCF-Murder-Stats.pdf") as pdf:
        table = pdf.pages[0].extract_tables()[0]
    cols = ["division",
            "murder_2025", "murder_2026", "murder_change", "murder_pct",
            "shooting_2025", "shooting_2026", "shooting_change", "shooting_pct",
            "persons_injured_2025", "persons_injured_2026",
            "rape_2025", "rape_2026", "rape_change", "rape_pct",
            "robbery_2025", "robbery_2026", "robbery_change", "robbery_pct",
            "break_in_2025", "break_in_2026", "break_in_change", "break_in_pct",
            "total_2025", "total_2026", "total_change", "total_pct"]
    records = []
    for r in table[1:]:
        r = [" ".join(str(c).split()) if c is not None else "" for c in r]
        rec = dict(zip(cols, r))
        for c in cols[1:]:
            rec[c] = float(rec[c].replace("%", "")) if c.endswith("_pct") else int(rec[c])
        records.append(rec)
    return pd.DataFrame(records)


# Create the murder count list by year.
def build_murder_counts() -> pd.DataFrame:
    """Make the murder count list. Example: 1980 has 889 murders."""
    rows = []
    with pdfplumber.open(RAW_DIR / "JCF-Murder-Counts.pdf") as pdf:
        for page in pdf.pages:
            for line in (page.extract_text() or "").splitlines():
                m = re.match(r"^\s*(19\d{2}|20\d{2})\s+([\d,]+)\.00\s*$", line)
                if m:
                    rows.append({"year": int(m.group(1)), "murders": int(m.group(2).replace(",", ""))})
    return pd.DataFrame(rows).drop_duplicates("year").sort_values("year").reset_index(drop=True)


# Check that all the lists contain the right data.
def validate(fines, divisions, murders) -> None:
    """Check that the saved lists have the correct data."""
    assert list(fines["cons"]) == list(range(1, 148)), "fines: CONS# must run 1..147 with no gaps"
    empty = fines[(fines["section"] == "") | fines["section"].isna() | (fines["section"] == "None")]
    assert empty.empty, f"fines: rows with no section code: {list(empty.cons)}"
    assert len(divisions) == 20 and divisions.iloc[-1]["division"] == "Grand Total"
    assert murders.set_index("year").loc[1980, "murders"] == 889
    assert murders.set_index("year").loc[2005, "murders"] == 1674
    print(f"OK fines={len(fines)} rows | divisions={len(divisions)} rows | "
          f"murder years={murders.year.min()}-{murders.year.max()}")


# Create and save all three lists.
def main():
    """Create and save all three lists."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    fines, divisions, murders = build_fines(), build_division_stats(), build_murder_counts()
    validate(fines, divisions, murders)
    fines.to_csv(PROCESSED_DIR / "fines.csv", index=False)
    divisions.to_csv(PROCESSED_DIR / "division_crime_2025_2026.csv", index=False)
    murders.to_csv(PROCESSED_DIR / "murder_counts.csv", index=False)
    print(f"Wrote 3 CSVs to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()