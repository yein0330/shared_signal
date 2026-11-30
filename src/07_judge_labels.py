#!/usr/bin/env python3
"""
[Analysis-3] 로컬 LLM judge로 로컬 SLM 응답 정오 라벨 재판정 (Token-F1 임계값 대체)
- LongMemEval 공식 평가 프롬프트 구성을 따름 (일반 / knowledge-update / preference / abstention)
- 첫 토큰의 yes/no 확률로 판정하여 p_yes도 함께 저장
"""
import argparse
import glob
import json
import re

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = ("I will give you a question, a correct answer, and a response from a model. "
        "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
        "If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, "
        "you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. "
        "If the response lists several candidates without committing to the correct one, answer no.")
KU = (" If the response contains some previous information along with an updated answer, the response should be considered "
      "as correct as long as the updated answer is the required answer.")
PREF = ("I will give you a question, a rubric for desired personalized response, and a response from a model. "
        "Please answer yes if the response satisfies the desired response. Otherwise, answer no. "
        "The model does not need to reflect all the points in the rubric. "
        "The response is correct as long as it recalls and utilizes the user's personal information correctly.")
ABS = ("I will give you an unanswerable question, an explanation, and a response from a model. "
       "Please answer yes if the model correctly identifies the question as unanswerable. "
       "The model could say that the information is incomplete, or some other information is given but the asked information is not.")


def extract_question(q):
    q = re.sub(r"\n(Assistant \(answer concisely\)|Answer concisely):\s*$", "", q.strip())
    return re.sub(r"^(User|Question):\s*", "", q).strip()


def build_prompt(rec):
    q = extract_question(rec["query"])
    golds = [str(a) for a in rec["answers"]]
    gold = golds[0] if len(golds) == 1 else " / ".join(golds) + " (any of these is acceptable)"
    resp = rec["local_pred"]
    if rec["id"].endswith("_abs") or (rec["dataset"] == "coqa_val" and golds[0].strip().lower() == "unknown"):
        expl = gold if rec["id"].endswith("_abs") else "The passage does not contain this information."
        return f"{ABS}\n\nQuestion: {q}\n\nExplanation: {expl}\n\nModel Response: {resp}\n\nDoes the model correctly identify the question as unanswerable? Answer yes or no only."
    if rec["subtype"] == "single-session-preference":
        return f"{PREF}\n\nQuestion: {q}\n\nRubric: {gold}\n\nModel Response: {resp}\n\nIs the model response correct? Answer yes or no only."
    head = BASE + (KU if rec["subtype"] == "knowledge-update" else "")
    return f"{head}\n\nQuestion: {q}\n\nCorrect Answer: {gold}\n\nModel Response: {resp}\n\nIs the model response correct? Answer yes or no only."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_glob", default="data/features_ext/*.pt")
    ap.add_argument("--out", default="data/features_ext/judge_labels.json")
    ap.add_argument("--judge_model", default="Qwen/Qwen2.5-7B-Instruct")
    args = ap.parse_args()

    recs = []
    for p in sorted(glob.glob(args.features_glob)):
        recs += list(torch.load(p, weights_only=False).values())
    print(f"[Judge] {len(recs)}건 | model={args.judge_model}")

    tok = AutoTokenizer.from_pretrained(args.judge_model)
    model = AutoModelForCausalLM.from_pretrained(args.judge_model, dtype=torch.bfloat16, device_map="auto").eval()
    yes_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ["yes", "Yes"]]
    no_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ["no", "No"]]

    out = {}
    with torch.no_grad():
        for r in tqdm(recs):
            msgs = [{"role": "user", "content": build_prompt(r)}]
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
            p = F.softmax(model(input_ids=ids, logits_to_keep=1).logits[0, -1].float(), -1)
            py, pn = p[yes_ids].sum().item(), p[no_ids].sum().item()
            out[r["id"]] = {"judge": int(py > pn), "p_yes": py / (py + pn + 1e-12)}
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"[Done] -> {args.out} | judge acc={sum(v['judge'] for v in out.values()) / len(out):.3f}")


if __name__ == "__main__":
    main()
