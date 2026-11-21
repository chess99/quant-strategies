"""Audit membership dates before loading any prices."""
import argparse
import hashlib
from pathlib import Path

from quant_research.result_export import write_local_result_manifest


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
ANNOUNCEMENTS = (
    ("2020-12-14", 26, {"SH688036", "SH600150"}, {"SH601018", "SZ002466"},
     "https://big5.sse.com.cn/site/cht/www.sse.com.cn/market/sseindex/diclosure/c/c_20201127_5268298.shtml"),
    ("2021-06-15", 25, {"SH688111", "SH688363"}, {"SH603156", "SH601577"},
     "https://www.sse.com.cn/market/sseindex/diclosure/c/c_20210528_5476672.shtml"),
)


def members(intervals, date):
    return {symbol for symbol, first, last in intervals if first <= date <= last}


def classify(removed, before500, after500, before1000, after1000):
    new500 = removed & (after500 - before500)
    new1000 = removed & (after1000 - before1000)
    return new500, new1000, removed - (new500 | new1000)


def audit(root):
    calendar = root / "calendars/day.txt"
    dates = calendar.read_text().split()
    inputs = {n: root / f"instruments/csi{n}.txt" for n in (300, 500, 1000)}
    rows = {n: [line.split() for line in p.read_text().splitlines()] for n, p in inputs.items()}
    batches = []
    announcements = []

    for i, (prev, day) in enumerate(zip(dates, dates[1:]), start=1):
        if not ("2018" <= day[:4] <= "2022" and day[5:7] in {"06", "12"}):
            continue
        before, after = [{n: members(rows[n], date) for n in rows} for date in (prev, day)]
        added, removed = after[300] - before[300], before[300] - after[300]
        for effective, count, check_added, check_removed, url in ANNOUNCEMENTS:
            if day[:7] == effective[:7] and (day == effective or min(len(added), len(removed)) >= 10):
                announcements.append(dict(
                    official_effective=effective, observed_date=day,
                    official_changes=count, added=len(added), removed=len(removed),
                    official_example_additions_found=sorted(added & check_added),
                    official_example_removals_found=sorted(removed & check_removed), url=url,
                ))
        if min(len(added), len(removed)) < 10:
            continue
        coverage = {n: [len(before[n]), len(after[n])] for n in rows}
        missing = removed if any(min(coverage[n]) < n for n in rows) else set()
        new500, new1000, neither = classify(
            removed - missing, before[500], after[500], before[1000], after[1000],
        )
        batches.append(dict(
            date=day, added=len(added), removed=len(removed),
            additions500=len(new500), additions1000=len(new1000),
            both=len(new500 & new1000), neither=len(neither), missing_membership=len(missing),
            existing_target_without_migration=len(neither & (after[500] | after[1000])),
            coverage=coverage, entry=dates[i + 1], exit=dates[i + 21],
            mature_in_development=dates[i + 21] <= "2022-12-31",
        ))

    return dict(
        experiment="csi300-index-deletion-membership-audit", status="blocked-membership-timing",
        inputs=[dict(dataset="Qlib community CN membership and exchange calendar",
                     start="2018-01-01", end="2022-12-31")],
        input_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in [calendar, *inputs.values()]},
        announcements=announcements, vendor_month_end_batches=batches,
        price_data_read=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qlib-root", type=Path, default=REPO / "data/qlib/cn_data")
    args = parser.parse_args()
    write_local_result_manifest(
        HERE, audit(args.qlib_root), source_paths=[Path(__file__)], repo_root=REPO,
    )
