# JLPT Detector (V3)

> **Krittamet Supharatana**

A Japanese-to-Thai translation and vocabulary-mining tool powered by Google's Gemini API.
[Streamlit](https://jlpt-detector-krittamet-supharatana.streamlit.app/)

## Overview

JLPT Detector is a Streamlit web application designed to support Japanese language learning. It provides two main features:

- **Japanese–Thai Translation:** Translates Japanese text into Thai while aiming to preserve their original meaning, tone, and register.
- **Vocabulary Extraction:** Identifies useful Japanese vocabulary, normalizes words into their dictionary forms, and assigns estimated JLPT difficulty levels.

The project is intended particularly for intermediate-to-advanced Japanese learners who want to explore vocabulary beyond basic materials.

## V3 Highlights

- Gemini-powered Japanese–Thai translation and vocabulary extraction.
- Dictionary-form normalization and contextual reading identification.
- JLPT classification based on an unofficial vocabulary dataset.
- A custom **N0** category for specialist terminology, proverbs, archaic or literary words, and old or rare spellings beyond the conventional JLPT examination.
- Adjustable JLPT difficulty threshold and vocabulary extraction limit.
- Tabular vocabulary results with .CSV export.
- Improved interface and layout, including multilingual UI.

> **Note:** JLPT levels are unofficial estimates based on the selected vocabulary dataset and Gemini's judgement. N0 is a custom category, not an official JLPT level.

## Background

I am an advanced Japanese learner. This project combines language learning with NLP, particularly vocabulary extraction and lexical classification.

Rather than simply translating a passage or lexical mapping, I wanted to build a tool that helps learners examine the vocabulary contained within it.

## How Levels Are Assigned

1. If the word and its reading are in the JLPT list, the listed level is used.
2. Otherwise, a separate Gemini request checks it against the [N0 definition](dataset/n0_definition.txt).
3. If it is not N0, Gemini's N1–N5 estimate is used.

## N0 Evaluation

The N0 definition was tested with `gemini-3.5-flash-lite` on 180 randomly selected, stratified words (30 labelled N0), averaged over five runs.

| Precision | Recall | F1 |
|---|---|---|
| 0.861 | 0.867 | 0.864 |

These are development-set scores: the definition was revised after seeing errors on these words, so performance on new text may be lower. Labels come from source categories and were not individually reviewed. To rerun the evaluation:

```bash
uv run python evaluation/evaluate_n0.py
```

## Vocabulary Dataset

**Dataset:** [JLPT_Vocabulary](https://github.com/Bluskyo/JLPT_Vocabulary)

- **Original source:** Vocabulary data from [Tanos](https://www.tanos.co.uk/jlpt/), licensed under Creative Commons by Jonathan Waller.
- **Dataset preparation:** Rearranged and normalized by Isak Mikalsen.
- **Format:** JSON.
- **Coverage:** Approximately 8,138 written expressions.
- **Classification:** N1–N5.

The dataset distinguishes written expressions, meaning that different orthographic forms such as 挨拶 and あいさつ are represented separately. This is a useful distinction for vocabulary learning, although it means that the dataset does not include every possible spelling.

I chose this dataset because it provides a relatively clean and practical reference for JLPT vocabulary classification and official JLPT vocabulary lists are no longer available.

### Dataset Citation

```bibtex
@misc{Bluskyo_JLPT_Vocabulary,
    author       = {Mikalsen, Isak},
    title        = {{JLPT\_Vocabulary}},
    year         = {2026},
    month        = apr,
    version      = {1.5-2026-04-30},
    howpublished = {\url{https://github.com/Bluskyo/JLPT_Vocabulary}},
    note         = {Data set. Accessed: 2026-11-28}
}
```

## Other Sources

The N0 test sets also draw on:

- [JMdict](https://www.edrdg.org/jmdict/j_jmdict.html), property of the Electronic Dictionary Research and Development Group, used under the Group's [licence](https://www.edrdg.org/edrdg/licence.html).
- [kyujitai.js](https://github.com/hakatashi/kyujitai.js), for old character forms (旧字体).

## Development Environment

This project uses [`uv`](https://docs.astral.sh/uv/) for Python environment and dependency management. See `pyproject.toml` for the project dependencies.

I recommend `uv` as a lightweight alternative to heavier environment-management workflows. This project does not use `anaconda`.

## Running Locally

1. Add your Gemini API key to `.streamlit/secrets.toml`:

   ```toml
   GEMINI_API_KEY = "your-api-key"
   ```

2. Install the dependencies and start the app:

   ```bash
   uv sync
   uv run streamlit run app.py
   ```