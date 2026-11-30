#!/usr/bin/env python3
"""
[Step 1] 표준 벤치마크(LongBench, LongMemEval, CoQA) 수집 및 통합 JSONL 변환 스크립트
- 단일 턴 Multi-Hop QA와 멀티턴 장기 대화 벤치마크를 동일한 스키마로 변환합니다.
- 선택적으로 개인 연구 스냅샷(YenYein/shared-prefill-research)도 함께 내려받을 수 있습니다.
"""
import argparse
import json
import os
import subprocess
import yaml
from datasets import load_dataset
from huggingface_hub import hf_hub_download, snapshot_download


def save_jsonl(records, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[Saved] {len(records):4d}건 -> {path}")


def collect_longbench(subsets, max_per_subset=100):
    all_records = []
    for sub in subsets:
        print(f"[Downloading] zai-org/LongBench ({sub})...")
        try:
            ds = load_dataset("zai-org/LongBench", sub, split="test", trust_remote_code=True)
        except Exception as e:
            print(f"[Warn] zai-org/LongBench 로드 실패({e}), THUDM/LongBench로 재시도...")
            ds = load_dataset("THUDM/LongBench", sub, split="test", trust_remote_code=True)

        for i, row in enumerate(ds):
            if i >= max_per_subset:
                break
            ctx = row["context"].strip()
            all_records.append({
                "id": f"lb_{sub}_{row.get('_id', i)}",
                "dataset": f"longbench_{sub}",
                "task_type": "single_turn",
                "subtype": sub,
                "turns": [{"role": "Document", "content": ctx}],
                "context": ctx,
                "query": f"Question: {row['input'].strip()}\nAnswer concisely:",
                "answers": row["answers"] if isinstance(row["answers"], list) else [str(row["answers"])]
            })
    return all_records


def collect_longmemeval_oracle(max_samples=200, filter_types=None):
    print("[Downloading] xiaowu0162/longmemeval-cleaned (longmemeval_oracle.json)...")
    local_json = hf_hub_download(
        repo_id="xiaowu0162/longmemeval-cleaned",
        filename="longmemeval_oracle.json",
        repo_type="dataset"
    )
    with open(local_json, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    records = []
    for i, item in enumerate(raw_data):
        qtype = item.get("question_type", "unknown")
        if filter_types and qtype not in filter_types:
            continue

        turns = []
        formatted_lines = []
        sessions = item.get("haystack_sessions", [])
        dates = item.get("haystack_dates", [None] * len(sessions))

        for s_idx, sess in enumerate(sessions):
            date_tag = f" ({dates[s_idx]})" if s_idx < len(dates) and dates[s_idx] else ""
            for msg in sess:
                role = "User" if msg.get("role", "").lower() == "user" else "Assistant"
                content = msg.get("content", "").strip()
                turns.append({"role": role, "content": content, "session_id": s_idx, "date": date_tag})
                formatted_lines.append(f"{role}{date_tag}: {content}")

        ans = item.get("answer", "")
        records.append({
            "id": f"lme_{item.get('question_id', i)}",
            "dataset": "longmemeval_oracle",
            "task_type": "multi_turn",
            "subtype": qtype,
            "turns": turns,
            "context": "\n".join(formatted_lines),
            "query": f"User: {item['question'].strip()}\nAssistant (answer concisely):",
            "answers": ans if isinstance(ans, list) else [str(ans)]
        })
        if len(records) >= max_samples:
            break
    return records


def collect_coqa(max_samples=200, min_turns=6):
    print("[Downloading] stanfordnlp/coqa (validation)...")
    ds = load_dataset("stanfordnlp/coqa", split="validation")
    records = []

    for i, row in enumerate(ds):
        questions = row["questions"]
        answers = row["answers"]["input_text"]
        if len(questions) < min_turns:
            continue

        turns = [{"role": "Passage", "content": row["story"].strip()}]
        formatted_lines = [f"Passage: {row['story'].strip()}"]

        for q_prev, a_prev in zip(questions[:-1], answers[:-1]):
            turns.append({"role": "User", "content": q_prev.strip()})
            turns.append({"role": "Assistant", "content": a_prev.strip()})
            formatted_lines.append(f"User: {q_prev.strip()}")
            formatted_lines.append(f"Assistant: {a_prev.strip()}")

        records.append({
            "id": f"coqa_val_{i}",
            "dataset": "coqa_val",
            "task_type": "multi_turn",
            "subtype": row.get("source", "general"),
            "turns": turns,
            "context": "\n".join(formatted_lines),
            "query": f"User: {questions[-1].strip()}\nAssistant (answer concisely):",
            "answers": [answers[-1].strip()]
        })
        if len(records) >= max_samples:
            break
    return records


def download_personal_snapshot(repo_id, target_dir="data/prefill-transfer"):
    print(f"[Downloading Personal Snapshot] {repo_id} -> {target_dir}")
    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=target_dir)
    subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=target_dir, check=True)
    subprocess.run(["tar", "-xzf", "shared-prefill-research.tar.gz"], cwd=target_dir, check=True)
    extracted_dir = os.path.join(target_dir, "shared-prefill-research")
    if os.path.exists(os.path.join(extracted_dir, "verify_transfer.py")):
        subprocess.run(["python3", "verify_transfer.py"], cwd=extracted_dir, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ds_dir = cfg["paths"]["datasets_dir"]
    dc = cfg["data_collection"]

    if dc.get("download_personal_snapshot", False):
        download_personal_snapshot(dc["personal_snapshot_repo"])

    lb = collect_longbench(dc["longbench_subsets"], dc["longbench_max_per_subset"])
    save_jsonl(lb, os.path.join(ds_dir, f"longbench_multihop_{len(lb)}.jsonl"))

    lme = collect_longmemeval_oracle(dc["longmemeval_max_samples"], dc["longmemeval_filter_types"])
    save_jsonl(lme, os.path.join(ds_dir, f"longmemeval_oracle_{len(lme)}.jsonl"))

    coqa = collect_coqa(dc["coqa_max_samples"], dc["coqa_min_turns"])
    save_jsonl(coqa, os.path.join(ds_dir, f"coqa_multiturn_{len(coqa)}.jsonl"))

    combined = lb + lme + coqa
    save_jsonl(combined, os.path.join(ds_dir, f"unified_benchmark_{len(combined)}.jsonl"))


if __name__ == "__main__":
    main()
