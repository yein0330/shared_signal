#!/usr/bin/env python3
"""
[Analysis-1] 역분석용 다양 과제 벤치마크 구성
- 대화형: CoQA (기존 Step 1 결과 재사용)
- 멀티홉: LongBench hotpotqa / 2wikimqa / musique
- 단일문서: LongBench qasper / multifieldqa_en / narrativeqa
- 장기기억: LongMemEval oracle 6개 question_type 층화 추출
"""
import argparse
import importlib.util
import os
import shutil

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("collect01", os.path.join(_here, "01_collect_datasets.py"))
c01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c01)

LME_TYPES = ["single-session-user", "single-session-assistant", "single-session-preference",
             "multi-session", "knowledge-update", "temporal-reasoning"]
LB_SUBSETS = ["hotpotqa", "2wikimqa", "musique", "qasper", "multifieldqa_en", "narrativeqa"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/datasets")
    ap.add_argument("--lb_per_subset", type=int, default=100)
    ap.add_argument("--lme_per_type", type=int, default=40)
    ap.add_argument("--coqa_src", default="data/datasets/coqa_multiturn_200.jsonl")
    args = ap.parse_args()

    shutil.copy(args.coqa_src, os.path.join(args.out_dir, "div_coqa.jsonl"))
    print(f"[Copied] {args.coqa_src} -> div_coqa.jsonl")

    lb = c01.collect_longbench(LB_SUBSETS, args.lb_per_subset)
    c01.save_jsonl(lb, os.path.join(args.out_dir, "div_longbench.jsonl"))

    lme = []
    for t in LME_TYPES:
        lme += c01.collect_longmemeval_oracle(args.lme_per_type, [t])
    c01.save_jsonl(lme, os.path.join(args.out_dir, "div_longmemeval.jsonl"))


if __name__ == "__main__":
    main()
