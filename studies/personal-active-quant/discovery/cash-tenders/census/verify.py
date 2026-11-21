"""Verify the locally archived CNINFO page and candidate transcription."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
from pathlib import Path


def load(path, delimiter):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source, delimiter=delimiter))


def verify(directory, year):
    pages = defaultdict(list)
    for row in load(directory / "pages.tsv", "\t"):
        pages[row["query"]].append(row)

    query_ids = {}
    for query, rows in pages.items():
        collected = []
        last = 0
        for page, row in enumerate(rows, start=1):
            ids = row["announcement_ids"].split()
            first = int(row["first_row"])
            end = int(row["last_row"])
            assert int(row["page"]) == page and first == last + 1
            assert first + len(ids) - 1 == end
            collected.extend(ids)
            last = end
        assert {int(row["display_total"]) for row in rows} == {last}
        assert len(set(collected)) == len(collected) == last
        query_ids[query] = collected

    narrow = query_ids["要约收购报告书"]
    broad = query_ids["要约收购"]
    assert set(narrow).issubset(broad)
    hits = load(directory / "report-hits.tsv", "\t")
    assert [row["announcement_id"] for row in hits] == narrow
    assert all(date.fromisoformat(row["date"]).year == year for row in hits)

    rounds = load(directory / "candidates.csv", ",")
    assert len({row["round_id"] for row in rounds}) == len(rounds)
    assert sorted((row["first_summary_date"], row["issuer"]) for row in rounds) == sorted(
        (row["date"], row["issuer"]) for row in hits if row["classification"] == "首次摘要"
    )
    counts = Counter(row["classification"] for row in rounds)
    assert set(counts).issubset({"cash_partial", "excluded_full"})
    assert all(row["first_summary_pdf"].lower().endswith(".pdf") for row in rounds)
    print(f"{year}: {len(narrow)} narrow hits, {len(broad)} broad hits, "
          f"{len(rounds)} first summaries, {counts['cash_partial']} cash partial tenders")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, choices=(2023, 2024), action="append")
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    for year in args.year or (2024, 2023):
        verify(base if year == 2024 else base / str(year), year)


if __name__ == "__main__":
    main()
