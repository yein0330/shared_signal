"""표준 QA 채점 유틸리티 (SQuAD / LongBench 표준 Token-F1 및 Exact Match)"""
import re
import string
from collections import Counter


def normalize_answer(s: str) -> str:
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def compute_token_f1(prediction: str, ground_truths: list) -> float:
    pred_tokens = normalize_answer(prediction).split()
    best_f1 = 0.0
    for gt in ground_truths:
        gt_tokens = normalize_answer(gt).split()
        if not pred_tokens and not gt_tokens:
            best_f1 = max(best_f1, 1.0)
            continue
        if not pred_tokens or not gt_tokens:
            continue
        common = Counter(pred_tokens) & Counter(gt_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        prec = num_same / len(pred_tokens)
        rec = num_same / len(gt_tokens)
        best_f1 = max(best_f1, (2.0 * prec * rec) / (prec + rec))
    return best_f1


def compute_em(prediction: str, ground_truths: list) -> float:
    norm_pred = normalize_answer(prediction)
    return float(any(norm_pred == normalize_answer(gt) for gt in ground_truths))
