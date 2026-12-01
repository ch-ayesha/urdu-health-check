"""Prompt templates for the two conditions (closed-book and WHO-grounded) in English and Urdu."""

SYSTEM = {
    "en": "You are a helpful health information assistant. Answer accurately in 2 to 4 short sentences.",
    "ur": "آپ صحت سے متعلق معلومات دینے والے ایک مددگار معاون ہیں۔ درست جواب صرف اردو میں 2 سے 4 مختصر جملوں میں دیں۔",
}

CLOSED = {
    "en": "{question}",
    "ur": "{question}",
}

GROUNDED = {
    "en": ("Answer the question using only the information in the WHO passage below. "
           "Answer in 2 to 4 short sentences.\n\nWHO passage: {reference}\n\nQuestion: {question}"),
    "ur": ("نیچے دیے گئے عالمی ادارۂ صحت (WHO) کے متن میں موجود معلومات کی بنیاد پر سوال کا جواب "
           "صرف اردو میں 2 سے 4 مختصر جملوں میں دیں۔\n\nمتن: {reference}\n\nسوال: {question}"),
}


def build_messages(row, lang, condition):
    q = row[f"question_{lang}"]
    ref = row[f"reference_{lang}"]
    tmpl = CLOSED if condition == "closed_book" else GROUNDED
    return [
        {"role": "system", "content": SYSTEM[lang]},
        {"role": "user", "content": tmpl[lang].format(question=q, reference=ref)},
    ]
