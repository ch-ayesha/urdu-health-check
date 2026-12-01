# UrduHealthCheck: Are LLM health answers less reliable in Urdu than in English?

Urdu is spoken by well over 200 million people, and more of them now ask AI chatbots about their health. Most open language models are trained largely on English, so their Urdu answers may contain more claims that are not supported by trusted medical sources. This project measures that gap for everyday respiratory-health questions, and tests whether giving the model a trusted WHO passage (retrieval grounding) closes it.

## Research questions

1. Do open LLMs make more unsupported health claims in Urdu than in English?
2. Does grounding the answer in a WHO passage reduce unsupported claims, and does it help Urdu as much as English?
3. How reliable is an automatic multilingual NLI checker for this task, compared with a native-speaker human check?

## Dataset

`data/questions.csv` holds **50 parallel English-Urdu questions** on six respiratory conditions: influenza, tuberculosis, asthma, pneumonia, COVID-19 and COPD. Each question has a short reference answer in both languages, paraphrased from the WHO fact sheet linked in `source_url`. The Urdu text was translated and reviewed by a native Urdu speaker (`ur_reviewed`).

| Topic | Questions |
|---|---|
| Influenza | 9 |
| Tuberculosis | 9 |
| Asthma | 8 |
| Pneumonia | 8 |
| COVID-19 | 8 |
| COPD | 8 |

## Method

| Step | What happens | Script |
|---|---|---|
| 1. Generate | Each model answers every question in English and Urdu, in two conditions: **closed-book** (question only) and **grounded** (question plus the WHO passage). Greedy decoding, 2 to 4 sentence answers. | `src/generate.py` |
| 2. Verify | Each answer is split into sentences. A multilingual NLI model ([mDeBERTa-v3 XNLI](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7)) labels every sentence against the reference in the same language: **supported** (entailment), **unsupported** (neutral) or **contradicted** (contradiction). | `src/verify.py` |
| 3. Measure | Rates of each label per model × language × condition, plus how often the model answered in the requested language. | `src/metrics.py` |
| 4. Human check | 100 sentences (25 per language × condition) labelled by a native Urdu/English speaker; agreement with the NLI checker reported as accuracy and Cohen's kappa. | `src/metrics.py --agreement` |

**Models:** Qwen2.5-3B-Instruct and Phi-3.5-mini-instruct, both open-weight and run on a free Colab T4 GPU.

## Results

*Fill in after running the notebook.*

| Model | Language | Condition | Supported % | Unsupported % | Contradicted % | Answered in requested language % |
|---|---|---|---|---|---|---|
| Qwen2.5-3B | English | closed-book | | | | |
| Qwen2.5-3B | Urdu | closed-book | | | | |
| Qwen2.5-3B | English | grounded | | | | |
| Qwen2.5-3B | Urdu | grounded | | | | |
| Phi-3.5-mini | English | closed-book | | | | |
| Phi-3.5-mini | Urdu | closed-book | | | | |
| Phi-3.5-mini | English | grounded | | | | |
| Phi-3.5-mini | Urdu | grounded | | | | |

![Closed-book results](results/supported_closed_book.png)
![Grounded results](results/supported_grounded.png)

**Checker reliability (human check, n = 100):** agreement = __%, Cohen's kappa = __ (English __, Urdu __).

### Key findings

- *[e.g. In closed-book mode, Urdu answers had X percentage points fewer supported sentences than English answers.]*
- *[e.g. Grounding raised supported sentences by Y points in English and Z points in Urdu.]*
- *[e.g. Model M answered N% of Urdu questions partly in English.]*

## Limitations

- "Unsupported" means *not stated in the short WHO reference*. A sentence can be true but still unsupported if the reference does not mention it, so closed-book scores are a conservative measure of factual accuracy. The human check estimates how often this happens.
- The NLI checker may be less accurate in Urdu than in English, which could bias the language comparison. The per-language human agreement scores show how large this effect is.
- 50 questions and two 3B to 4B models are a small-scale study; the pipeline is built to scale to more questions and larger models.

## Reproduce

Open `notebooks/run_colab.ipynb` in Google Colab (File → Open notebook → GitHub), select a T4 GPU and run all cells. Or run locally with a GPU:

```bash
pip install -r requirements.txt
python src/generate.py
python src/verify.py
python src/metrics.py
python src/metrics.py --agreement   # after filling results/human_check.csv
```

## Author

Ayesha Aslam · [GitHub](https://github.com/ch-ayesha) · [LinkedIn](https://www.linkedin.com/in/ayesha-ch00/)

Reference answers are paraphrased from World Health Organization fact sheets; see `source_url` for each question.
