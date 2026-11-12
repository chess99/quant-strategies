"""按原始六轮规格审计本地日频研究平台。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from quant_research.completion_audit import build_completion_audit  # noqa: E402
from quant_research.paths import data_path  # noqa: E402
from quant_research.result_export import public_metadata  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=data_path("quant-research"),
    )
    parser.add_argument(
        "--qlib-root",
        type=Path,
        default=data_path("qlib/cn_data"),
        help="Qlib cn_data 目录",
    )
    parser.add_argument("--verify-hashes", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = public_metadata(build_completion_audit(
        ROOT,
        args.data_root,
        qlib_root=args.qlib_root,
        verify_hashes=args.verify_hashes,
    ), repo_root=ROOT)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
