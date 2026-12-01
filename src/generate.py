"""Step 1: generate answers for every question x language x condition x model.

Usage (Colab GPU):  python src/generate.py --models Qwen/Qwen2.5-3B-Instruct microsoft/Phi-3.5-mini-instruct
Output: results/answers.csv  (resumable: rows already present are skipped)
"""
import argparse, gc, os
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from prompts import build_messages

LANGS = ["en", "ur"]
CONDITIONS = ["closed_book", "grounded"]


def run_model(model_id, questions, done, batch_size, max_new_tokens):
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto")
    model.eval()

    jobs = []
    for _, row in questions.iterrows():
        for lang in LANGS:
            for cond in CONDITIONS:
                if (model_id, row["id"], lang, cond) in done:
                    continue
                prompt = tok.apply_chat_template(build_messages(row, lang, cond),
                                                 tokenize=False, add_generation_prompt=True)
                jobs.append((row["id"], lang, cond, prompt))

    out = []
    for i in range(0, len(jobs), batch_size):
        batch = jobs[i:i + batch_size]
        enc = tok([j[3] for j in batch], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for (qid, lang, cond, _), t in zip(batch, texts):
            out.append({"model": model_id, "id": qid, "lang": lang, "condition": cond,
                        "answer": t.strip()})
        print(f"{model_id}: {min(i + batch_size, len(jobs))}/{len(jobs)}", flush=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["Qwen/Qwen2.5-3B-Instruct", "microsoft/Phi-3.5-mini-instruct"])
    ap.add_argument("--questions", default="data/questions.csv")
    ap.add_argument("--out", default="results/answers.csv")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=220)
    a = ap.parse_args()

    questions = pd.read_csv(a.questions)
    prev = pd.read_csv(a.out) if os.path.exists(a.out) else pd.DataFrame(
        columns=["model", "id", "lang", "condition", "answer"])
    done = set(zip(prev.model, prev.id, prev.lang, prev.condition))
    for m in a.models:
        rows = run_model(m, questions, done, a.batch_size, a.max_new_tokens)
        prev = pd.concat([prev, pd.DataFrame(rows)], ignore_index=True)
        prev.to_csv(a.out, index=False)           # save after each model
    print("saved", a.out, len(prev), "answers")


if __name__ == "__main__":
    main()
