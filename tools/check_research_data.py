"""检查本机研究数据的完整文件清单与可用能力。"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from tools.prepare_local_research import readiness  # noqa: E402
from quant_research.data.store import ResearchDataStore  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-hashes", action="store_true")
    args = parser.parse_args()
    report = readiness(ResearchDataStore(), verify_hashes=args.verify_hashes)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["local_research_ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
