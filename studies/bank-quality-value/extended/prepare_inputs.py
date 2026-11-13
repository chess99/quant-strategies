"""准备扩展研究的公开银行指标与宏观输入，不在账户回放中联网。"""

import argparse
import json

import pandas as pd

from run_extended import BASE,ROOT
from data_inputs import fetch_bank_special_inputs
from macro import prepare_macro_data


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--offline",action="store_true")
    args=parser.parse_args()
    master=pd.read_parquet(BASE/"results/2026-11-12__frozen-v2__local-cn-v7/inputs/master.parquet")
    target=ROOT/"data/quant-research/experiments/bank-quality-value/bank-special-2026-11-12"
    if args.offline:
        missing=[symbol for symbol in master.symbol if not (target/(symbol+".json")).exists()]
        if missing:
            raise FileNotFoundError("missing bank source records: "+",".join(missing))
    else:
        fetch_bank_special_inputs(sorted(master.symbol.unique()),target)
    from macro import load_macro_data
    macro=load_macro_data() if args.offline else prepare_macro_data()
    records=sum(len(json.loads((target/(s+".json")).read_text())["rows"]) for s in master.symbol)
    print("bank symbols",len(master),"public financial records",records)
    print("PMI months",len(macro["pmi"]),"bond months",len(macro["rates"]))
    print("Public sources may revise history; this preparation does not create strict vintage data.")


if __name__=="__main__":
    main()
