"""初轮报告导出的兼容入口，统一使用公开代码引用与修正后结果。"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / "extended"))
from export_initial import export  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path,
                        default=ROOT / "data/quant-research/experiments/bank-initial-correction")
    parser.add_argument("--output", type=Path,
                        default=HERE / "results/2026-11-12__frozen-v2__local-cn-v7")
    args = parser.parse_args()
    export(args.run, args.output)


if __name__ == "__main__":
    main()
