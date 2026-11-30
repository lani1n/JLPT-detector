# JLPT Detector (V4)

> **Krittamet Supharatana**

Translate Japanese text into Thai and mine its vocabulary for study, powered by Google's Gemini API.

**[Open the app](https://jlpt-detector-krittamet-supharatana.streamlit.app/)** · [Source code](https://github.com/lani1n/JLPT-detector)

## Overview

JLPT Detector is a Streamlit app for intermediate-to-advanced Japanese learners who want to study vocabulary from real texts.

- **Japanese–Thai translation** that aims to keep meaning, tone and register
- **Vocabulary mining** with dictionary forms, readings, Thai definitions and JLPT levels
- **Sentence mining** for Anki, with CSV download
- **N0**, a custom category for vocabulary beyond N1
- Interface in English, Thai and Japanese

## How to Use

1. Paste Japanese text (up to 6,000 characters).
2. Choose a focus level (N5–N1) and the maximum number of words (5–20).
3. Optionally include adjacent levels. With N1 selected, you can also include N0.
4. Select **Translate and analyse**.
5. Read the results as a list or table, or download the CSV.

The maximum is a limit, not a quota, so you may get fewer words. When adjacent levels are included, the focus level makes up at least 80% of the list.

## What is N0?

N0 is this project's own category, **not an official JLPT level**. It covers what lies beyond the examination: specialist terminology, proverbs, archaic or literary words, and old or rare spellings (旧字体, 同訓異字).

## How Levels Are Assigned

1. If the word and its reading are in the JLPT list, the listed level is used.
2. Otherwise, a separate Gemini request checks it against the [N0 definition](dataset/n0_definition.txt).
3. If it is not N0, Gemini's N5–N1 estimate is used.

All levels are unofficial.

## Sentence Mining

Each word comes with its source sentence, split in a way modelled on [Yomitan](https://github.com/yomidevs/yomitan):

- Sentences end at 。！？!? or a line break.
- A word inside 「」 or 『』 gives only the quoted part. A word outside keeps the whole quote in its sentence.

The word is bold in the list view. The CSV is plain text with the columns `expression`, `reading`, `definition`, `jlpt`, `example`; map them to your Anki fields when importing.

## Limitations

- **Inline furigana** (e.g. 強しいられていた from 青空文庫) is not removed. Without markup it cannot be told apart reliably from the text itself, especially with 義訓. Remove it before pasting if you can.
- **Repeated words:** the sentence comes from the first place the word's text appears, which may be inside a longer word or belong to another reading (人気: にんき / ひとけ).
- **Readings:** entries whose reading does not fit the spelling are dropped, but a wrong reading that fits can still appear.
- **Long input:** besides the character limit, the whole prompt is limited to 5,000 tokens, so dense text may be rejected below 6,000 characters.
- Translations, definitions and estimated levels can be wrong. Check them before studying.
- Submitted text is sent to Google's Gemini API.

## What's New in V4

- Fixed inconsistent JLPT levels (e.g. N5 returning N1 words)
- Added input limits
- More consistent readings and `CSV` output
- Sentence mining
- Furigana over kanji only
- Full-width setting labels, no longer cut off
- New eye-friendly colour palette and refined interface text
- Footer with notes and credits

## N0 Evaluation

The N0 definition was tested with `gemini-3.5-flash-lite` on 180 randomly selected, stratified words (30 labelled N0), averaged over five runs.

| Precision | Recall | F1 |
|---|---|---|
| 0.861 | 0.867 | 0.864 |

These are development-set scores: the definition was revised after seeing errors on these words, so performance on new text may be lower. Labels come from source categories and were not individually reviewed. To rerun:

```bash
uv run python evaluation/evaluate_n0.py
```

## Running Locally

Requires [`uv`](https://docs.astral.sh/uv/) and Python 3.14 or later (see `pyproject.toml`).

1. Add your Gemini API key to `.streamlit/secrets.toml`:

   ```toml
   GEMINI_API_KEY = "your-api-key"
   ```

2. Install the dependencies and start the app:

   ```bash
   uv sync
   uv run streamlit run app.py
   ```

## Project Structure

| File | Role |
|---|---|
| `app.py` | Streamlit interface |
| `ui_text.py` | Interface text in three languages |
| `nlp_logic.py` | Gemini request, filtering and sentence mining |
| `jlpt_lookup.py` | JLPT list lookup and level rules |
| `n0_judge.py` | N0 judgement |
| `furigana.py` | Reading check and furigana placement |
| `dataset/` | JLPT list and N0 definition |
| `evaluation/` | N0 evaluation script and test sets |

## Background

I am an advanced Japanese learner. This project combines language learning with NLP, particularly vocabulary extraction and lexical classification. Rather than only translating a passage, I wanted a tool that helps learners examine the vocabulary inside it.

## Credits

- **JLPT vocabulary:** [JLPT_Vocabulary](https://github.com/Bluskyo/JLPT_Vocabulary), prepared by Isak Mikalsen (8,138 written expressions, N1–N5, JSON), from lists by Jonathan Waller at [Tanos](https://www.tanos.co.uk/jlpt/) (CC BY). Official JLPT vocabulary lists are no longer published. Spellings are listed separately (挨拶 / あいさつ), and not every spelling is covered.
- **N0 test words:** [JMdict](https://www.edrdg.org/jmdict/j_jmdict.html), property of the Electronic Dictionary Research and Development Group, used under the Group's [licence](https://www.edrdg.org/edrdg/licence.html)
- **Old character forms (旧字体):** [kyujitai.js](https://github.com/hakatashi/kyujitai.js)
- **Built with:** Google Gemini and Streamlit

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