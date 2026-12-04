# UrduHealthCheck: Are LLM health answers less reliable in Urdu than in English?

Urdu is spoken by well over 200 million people, and more of them now ask AI chatbots about their health. Most open language models are trained largely on English, so their Urdu answers may contain more claims that are not supported by trusted medical sources. This project measures that gap for everyday respiratory-health questions, and tests whether giving the model a trusted WHO passage (retrieval grounding) closes it.

## Research questions

1. Do open LLMs make more unsupported health claims in Urdu than in English?
2. Does grounding the answer in a WHO passage reduce unsupported claims, and does it help Urdu as much as English?
3. How reliable is an automatic multilingual NLI checker for this task, compared with a native-speaker human check?

## Dataset

`data/questions.csv` holds **50 parallel English-Urdu questions** on six respiratory conditions: influenza, tuberculosis, asthma, pneumonia, COVID-19 and COPD. Each question has a short reference answer in both languages, paraphrased from the WHO fact sheet linked in `source_url`. The Urdu text was translated from English; the `ur_reviewed` column marks items that a native Urdu speaker has reviewed (none so far).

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
| 4. Human check | 100 sentences (25 per language × condition) labelled by a bilingual Urdu-English annotator; agreement with the NLI checker reported as accuracy and Cohen's kappa. Sentences the annotator found too garbled to judge are counted separately and left out of the agreement score. | `src/metrics.py --agreement` |

**Models:** Qwen2.5-3B-Instruct and Phi-3.5-mini-instruct, both open-weight and run on a free Colab T4 GPU.

## Results

| Model | Language | Condition | Supported % | Unsupported % | Contradicted % | Answered in requested language % |
|---|---|---|---|---|---|---|
| Qwen2.5-3B | English | closed-book | 33.9 | 58.9 | 7.1 | 100.0 |
| Qwen2.5-3B | Urdu | closed-book | 32.7 | 34.6 | 32.7 | 100.0 |
| Qwen2.5-3B | English | grounded | 71.2 | 28.8 | 0.0 | 100.0 |
| Qwen2.5-3B | Urdu | grounded | 87.5 | 7.1 | 5.4 | 100.0 |
| Phi-3.5-mini | English | closed-book | 23.1 | 73.7 | 3.2 | 100.0 |
| Phi-3.5-mini | Urdu | closed-book | 47.9 | 34.4 | 17.7 | 100.0 |
| Phi-3.5-mini | English | grounded | 63.1 | 35.7 | 1.2 | 100.0 |
| Phi-3.5-mini | Urdu | grounded | 85.7 | 6.8 | 7.5 | 98.0 |

![Closed-book results](results/supported_closed_book.png)
![Grounded results](results/supported_grounded.png)

**Checker reliability (human check, n = 82 after setting aside 18 garbled Urdu sentences):** agreement = 61.0%, Cohen's kappa = 0.22 (English 52.0%, kappa 0.16; Urdu 75.0%, kappa 0.45). Full output in `results/agreement.txt`.

### Key findings

- **Without a WHO passage, many Urdu answers were not readable Urdu.** In the human check, 15 of 17 closed-book Urdu sentences from Phi-3.5-mini and 3 of 8 from Qwen2.5-3B were too garbled to judge, while none of the English sentences were.
- **Closed-book Urdu answers contradicted WHO guidance more often than English ones:** 32.7% of Urdu sentences vs 7.1% of English sentences for Qwen2.5-3B, and 17.7% vs 3.2% for Phi-3.5-mini.
- **Grounding helped Urdu at least as much as English.** For Qwen2.5-3B, supported sentences rose from 32.7% to 87.5% in Urdu and from 33.9% to 71.2% in English (Phi-3.5-mini: 47.9% to 85.7% in Urdu, 23.1% to 63.1% in English). None of the 25 grounded Urdu sentences in the human check were garbled.

## Limitations

- "Unsupported" means *not stated in the short WHO reference*. A sentence can be true but still unsupported if the reference does not mention it, so closed-book scores are a conservative measure of factual accuracy. The human check estimates how often this happens.
- The NLI checker may be less accurate in Urdu than in English, which could bias the language comparison. The per-language human agreement scores show how large this effect is.
- The NLI checker scores sentences even when they are garbled, so closed-book Urdu "supported" rates overstate answer quality. This is most visible for Phi-3.5-mini, whose closed-book Urdu score (47.9%) is higher than its English score although most of its sampled Urdu sentences were unreadable.
- Agreement between the checker and the human annotator is low (Cohen's kappa 0.22 overall, 0.16 in English), so the percentages above are best read as rough comparisons, not exact error rates.
- Some answers, mostly Phi-3.5-mini in Urdu, repeat the same sentence or phrase; repeated sentences are scored more than once.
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
