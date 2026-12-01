"""Step 2: split each answer into sentences and check each one against the WHO reference
with a multilingual NLI model (entailment = supported, neutral = unsupported, contradiction = contradicted).

The premise is the reference in the SAME language as the answer, so English answers are checked
against the English WHO text and Urdu answers against the Urdu WHO text.
Output: results/claims.csv
"""
import argparse
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from textutils import split_sentences, in_expected_language

NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
LABEL_MAP = {"entailment": "supported", "neutral": "unsupported", "contradiction": "contradicted"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", default="results/answers.csv")
    ap.add_argument("--questions", default="data/questions.csv")
    ap.add_argument("--out", default="results/claims.csv")
    ap.add_argument("--nli_model", default=NLI_MODEL)
    ap.add_argument("--batch_size", type=int, default=32)
    a = ap.parse_args()

    ans = pd.read_csv(a.answers).fillna({"answer": ""})
    q = pd.read_csv(a.questions).set_index("id")

    rows = []
    for _, r in ans.iterrows():
        sents = split_sentences(r["answer"])
        lang_ok = in_expected_language(r["answer"], r["lang"])
        for k, s in enumerate(sents):
            rows.append({"model": r["model"], "id": r["id"], "lang": r["lang"],
                         "condition": r["condition"], "sent_idx": k, "sentence": s,
                         "premise": q.loc[r["id"], f"reference_{r['lang']}"],
                         "answer_in_expected_lang": lang_ok})
    claims = pd.DataFrame(rows)

    tok = AutoTokenizer.from_pretrained(a.nli_model)
    model = AutoModelForSequenceClassification.from_pretrained(a.nli_model)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev).eval()
    id2label = {i: l.lower() for i, l in model.config.id2label.items()}

    labels, probs = [], []
    for i in range(0, len(claims), a.batch_size):
        b = claims.iloc[i:i + a.batch_size]
        enc = tok(list(b.premise), list(b.sentence), truncation=True, max_length=512,
                  padding=True, return_tensors="pt").to(dev)
        with torch.no_grad():
            p = torch.softmax(model(**enc).logits, -1).cpu()
        for row in p:
            j = int(row.argmax())
            labels.append(LABEL_MAP[id2label[j]])
            probs.append(float(row[j]))
    claims["nli_label"] = labels
    claims["nli_confidence"] = probs
    claims.drop(columns=["premise"]).to_csv(a.out, index=False)
    print("saved", a.out, len(claims), "sentences")


if __name__ == "__main__":
    main()
