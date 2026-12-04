"""Step 3: aggregate results, draw charts and export a sample for human checking.

  python src/metrics.py                 -> results/summary.csv, results/*.png, results/human_check.csv
  python src/metrics.py --agreement     -> after filling human_label in results/human_check.csv,
                                           prints how often the NLI checker agrees with you
"""
import argparse, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from textutils import in_expected_language

ORDER = ["supported", "unsupported", "contradicted"]


def short(m):
    return m.split("/")[-1]


def summarise(claims, answers):
    g = claims.groupby(["model", "lang", "condition"])
    s = g.nli_label.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=ORDER, fill_value=0)
    s = (s * 100).round(1).add_suffix("_%")
    s["sentences"] = g.size()
    lang_ok = answers.assign(ok=[in_expected_language(a, l)
                                 for a, l in zip(answers.answer.fillna(""), answers.lang)])
    s["answers_in_expected_lang_%"] = (lang_ok.groupby(["model", "lang", "condition"]).ok.mean() * 100).round(1)
    return s.reset_index()


def chart(summary, out_dir):
    for cond in ["closed_book", "grounded"]:
        d = summary[summary.condition == cond]
        if d.empty:
            continue
        models = list(dict.fromkeys(d.model))
        fig, ax = plt.subplots(figsize=(7, 4))
        w = 0.35
        for k, lang in enumerate(["en", "ur"]):
            vals = [float(d[(d.model == m) & (d.lang == lang)]["supported_%"].sum()) for m in models]
            xs = [i + (k - 0.5) * w for i in range(len(models))]
            bars = ax.bar(xs, vals, w, label={"en": "English", "ur": "Urdu"}[lang])
            ax.bar_label(bars, fmt="%.0f%%", fontsize=9)
        ax.set_xticks(range(len(models)), [short(m) for m in models])
        ax.set_ylabel("Sentences supported by WHO reference (%)")
        ax.set_ylim(0, 100)
        ax.set_title(f"Supported health claims, English vs Urdu ({cond.replace('_', '-')})")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"supported_{cond}.png"), dpi=150)
        plt.close(fig)


def export_sample(claims, out, per_cell, seed):
    # stratified by language and condition so every cell of the results table is checked
    s = pd.concat([g.sample(n=min(per_cell, len(g)), random_state=seed)
                   for _, g in claims.groupby(["lang", "condition"])])
    q = pd.read_csv("data/questions.csv").set_index("id")
    s = s.assign(reference=[q.loc[i, f"reference_{l}"] for i, l in zip(s.id, s.lang)])
    s = s[["model", "id", "lang", "condition", "sentence", "reference", "nli_label"]].copy()
    s["human_label"] = ""   # fill with: supported / unsupported / contradicted
    s["notes"] = ""
    s.to_csv(out, index=False)
    print("human-check sample:", out, len(s), "rows")


def agreement(path):
    from sklearn.metrics import cohen_kappa_score
    if not os.path.exists(path):
        print("Run `python src/metrics.py` first to create", path)
        return
    h = pd.read_csv(path)
    h = h[h.human_label.astype(str).str.strip().isin(ORDER)]
    if h.empty:
        print("No human labels yet. Fill human_label with supported / unsupported / contradicted.")
        return
    # sentences the annotator marked as garbled (unreadable Urdu) are reported apart
    if "garbled" in h.columns:
        g = h.garbled.fillna("").astype(str).str.strip().str.lower() == "yes"
        print("garbled sentences per model x language x condition (garbled / checked):")
        for k, d in h.groupby(["model", "lang", "condition"]):
            print(f"  {short(k[0]):>22} {k[1]} {k[2]:<11}: {int(g[d.index].sum())} / {len(d)}")
        print(f"excluded {int(g.sum())} garbled sentences from agreement")
        h = h[~g]
    for name, d in [("all", h)] + list(h.groupby("lang")):
        acc = (d.human_label == d.nli_label).mean() * 100
        kappa = cohen_kappa_score(d.human_label, d.nli_label)
        print(f"{name:>3}: n={len(d):3d}  agreement={acc:.1f}%  Cohen's kappa={kappa:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--claims", default="results/claims.csv")
    ap.add_argument("--answers", default="results/answers.csv")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--per_cell", type=int, default=25,
                    help="sentences to hand-check per language x condition (4 cells -> 100 rows)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--agreement", action="store_true")
    a = ap.parse_args()
    hc = os.path.join(a.out_dir, "human_check.csv")
    if a.agreement:
        agreement(hc)
        return
    claims, answers = pd.read_csv(a.claims), pd.read_csv(a.answers)
    summary = summarise(claims, answers)
    summary.to_csv(os.path.join(a.out_dir, "summary.csv"), index=False)
    print(summary.to_string(index=False))
    chart(summary, a.out_dir)
    if not os.path.exists(hc):          # never overwrite your labels
        export_sample(claims, hc, a.per_cell, a.seed)


if __name__ == "__main__":
    main()
