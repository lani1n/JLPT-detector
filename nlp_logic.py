import os
import json
import math
from pathlib import Path
from google import genai
from google.genai import types
import streamlit as st
import pandas as pd
from furigana import split_furigana
from jlpt_lookup import (
    JLPT_LEVELS, allowed_levels, classify, load_data, lookup_jlpt
)
from n0_judge import judge_n0, load_definition


MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
# Limit shown to the user, counted on their text only
MAX_CHARS = 6_000
# Backend safety net, counted on the whole prompt (instructions + text)
MAX_INPUT_TOKENS = 5_000
client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

class InputTooLongError(ValueError):
    """The text is over MAX_CHARS or the prompt is over MAX_INPUT_TOKENS."""


def generate_json(prompt, schema, max_output_tokens=2048):
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema=schema,
            temperature=0,
            max_output_tokens=max_output_tokens
        )
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")

    try:
        return json.loads(response.text)

    except json.JSONDecodeError as error:
        raise RuntimeError(
            f"Unable to parse Gemini JSON response: {response.text[:300]}"
        ) from error


SENTENCE_ENDS = "。！？!?"
OPEN_QUOTES = "「『"
CLOSE_QUOTES = "」』"


def find_sentence(text, surface):
    """Return the sentence around the first occurrence of surface.

    Works like Yomitan: a word inside 「」 or 『』 gives only the quoted part,
    while a word outside keeps whole quotes as part of its sentence.
    """
    position = text.find(surface)

    if position < 0:
        return ""

    # Walk left to a sentence end, a line break or an unclosed quote
    start = position
    depth = 0

    while start > 0:
        char = text[start - 1]

        if char == "\n" or (depth == 0 and char in SENTENCE_ENDS + OPEN_QUOTES):
            break

        if char in CLOSE_QUOTES:
            depth += 1
        elif char in OPEN_QUOTES:
            depth -= 1

        start -= 1

    # Walk right the same way, keeping the end punctuation
    end = position + len(surface)
    # A quote may open inside the surface itself
    depth = max(0, sum(c in OPEN_QUOTES for c in surface)
                - sum(c in CLOSE_QUOTES for c in surface))

    while end < len(text):
        char = text[end]

        if char == "\n" or (depth == 0 and char in CLOSE_QUOTES):
            break

        end += 1

        if char in OPEN_QUOTES:
            depth += 1
        elif char in CLOSE_QUOTES:
            depth -= 1
        elif depth == 0 and char in SENTENCE_ENDS:
            # Keep runs such as ！？ together
            while end < len(text) and text[end] in SENTENCE_ENDS:
                end += 1
            break

    return text[start:end].strip()


def _select_vocabulary(
    focus_rows,
    adjacent_rows,
    max_words,
    n0_rows=None,
    allow_n0_only=False,
):
    """Select focus-first vocabulary while keeping focus >= 80% of output.

    MAX-WORD is an upper bound, not a quota. Normally at least one focus-level
    item is required. The sole exception is an N1 search with N0 explicitly
    enabled: if no N1 candidate exists, N0 candidates may be returned alone.
    """
    n0_rows = n0_rows or []

    if not focus_rows:
        if allow_n0_only:
            rows = n0_rows[:max_words]
            rows.sort(key=lambda row: JLPT_LEVELS.index(row["jlpt"]))
            return rows
        return []

    focus_target = math.ceil(max_words * 0.8)

    if len(focus_rows) >= focus_target:
        adjacent_limit = min(
            len(adjacent_rows),
            max_words - focus_target,
        )
        focus_limit = max_words - adjacent_limit
    else:
        focus_limit = min(len(focus_rows), max_words)
        adjacent_limit = min(
            len(adjacent_rows),
            max_words - focus_limit,
            focus_limit // 4,
        )

    rows = focus_rows[:focus_limit] + adjacent_rows[:adjacent_limit]
    # Stable sort: easiest to hardest; N0 is last (JLPT_LEVELS order).
    rows.sort(key=lambda row: JLPT_LEVELS.index(row["jlpt"]))
    return rows


def analyze_JLPT(
    text,
    output_csv,
    level="N3",
    max_words=20,
    no_N0_words=True,
    include_example=False,
    include_source=False,
    include_adjacent_levels=True
):
    """
    Translate Japanese text to Thai and mine its vocabulary.

    level                 : learner's focus level (N5-N1)
    max_words             : upper limit; the result may contain fewer words
    no_N0_words           : if True, exclude N0 words
    include_adjacent_levels: if True, allow the immediate official level(s)
                              adjacent to the focus level
    include_example : if True, add the source sentence (example) and the
                      word as it appears in it (surface) as columns
    include_source  : if True, add level_source (list / n0_judge / estimate)
                      as a column, for debugging

    Returns (translation, DataFrame).
    Raises InputTooLongError if the text exceeds MAX_CHARS or the prompt
    exceeds MAX_INPUT_TOKENS.
    """

    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string.")

    if not isinstance(max_words, int) or max_words < 1:
        raise ValueError("max_words must be a positive integer.")

    # Also validates level
    levels = allowed_levels(
        level,
        include_n0=not no_N0_words,
        include_adjacent=include_adjacent_levels,
    )

    # Fail before calling Gemini if a data file is missing
    load_data()
    n0_definition = load_definition()

    text = text.strip()

    # Checked first because it needs no API call
    if len(text) > MAX_CHARS:
        raise InputTooLongError(
            f"Input is too long ({len(text):,} characters). "
            f"The current limit is {MAX_CHARS:,} characters."
        )

    # Ask for focus-level candidates first, plus spares from permitted levels.
    # Python applies the actual level and ratio constraints after classification.
    max_candidates = max_words * 2
    focus_target = math.ceil(max_words * 0.8)

    # The levels Gemini may estimate. N0 is decided later by judge_n0
    estimate_levels = [x for x in JLPT_LEVELS if x != "N0"]

    adjacent_levels = [x for x in levels if x not in (level, "N0")]
    targets = [f"ระดับหลัก {level}"]

    if adjacent_levels:
        targets.append("ระดับข้างเคียง " + ", ".join(adjacent_levels))

    if "N0" in levels:
        targets.append(
            "คำระดับ N0 ที่ยากเกิน N1 (ศัพท์หายาก ศัพท์เฉพาะทาง สุภาษิต "
            "รูปเขียนเก่าหรือหายาก)"
        )

    schema = {
        "type": "OBJECT",
        "properties": {
            "translation": {"type": "STRING"},
            "vocabulary": {
                "type": "ARRAY",
                "maxItems": max_candidates,
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "surface": {"type": "STRING"},
                        "expression": {"type": "STRING"},
                        "reading": {"type": "STRING"},
                        "definition": {"type": "STRING"},
                        # All of N5-N1 stay available, so that the model
                        # is not forced to mislabel an easy word
                        "jlpt": {"type": "STRING", "enum": estimate_levels}
                    },
                    "required": [
                        "surface",
                        "expression",
                        "reading",
                        "definition",
                        "jlpt"
                    ]
                }
            }
        },
        "required": ["translation", "vocabulary"]
    }

    prompt = f"""
# บทบาท: คุณคือผู้เชี่ยวชาญภาษาญี่ปุ่นและศัพท์ระดับสูง และเป็นนักแปลขั้นสูงญี่ปุ่น-ไทย

ข้อความต้นฉบับ:

{text}

# หน้าที่
## งานที่ 1: การแปล (translation)
จงแปลข้อความทั้งหมดเป็นภาษาไทยอย่างครบถ้วนและสละสลวย
โดยอิงภาษาศาสตร์สังคมปฏิบัติ (sociopragmatics)
รักษาน้ำเสียง (tone) ระดับภาษา (register) และการแบ่งย่อหน้าของต้นฉบับ
ห้ามสรุปหรือตัดทอน

## งานที่ 2: การเก็บคำศัพท์ (vocabulary)
เลือกศัพท์ (lexemes) ที่มีคุณค่าในการเรียนรู้ ไม่เกิน {max_candidates} คำ
โดยต้องให้ความสำคัญกับระดับหลัก {level} ก่อนระดับอื่นเสมอ
ให้เสนอคำระดับหลักก่อน โดยมีเป้าหมายเบื้องต้น {focus_target} คำ
จาก max_words={max_words} แล้วจึงพิจารณาระดับข้างเคียงที่อนุญาต
เฉพาะ{" และ".join(targets)} เท่านั้น
เรียงผลลัพธ์โดยให้คำระดับหลักมาก่อน แล้วจึงเป็นระดับข้างเคียง
หากมีคำที่เข้าเกณฑ์ไม่เพียงพอ ให้ส่งเท่าที่พบ ห้ามแต่งคำหรือเติมคำจากระดับอื่น

# ข้อกำหนด
1. ไม่เลือกรูปไวยากรณ์ (文法)
2. ไม่เลือกคำช่วยทางไวยากรณ์ (助詞)
3. surface = รูปที่ปรากฏจริงในข้อความ คัดลอกมาตรงตัวอักษร (เช่น 味わい、食べさせて)
4. expression = รูปพจนานุกรม (辞書形) ของคำนั้น (เช่น 味わう、食べる)
   ต้องคงรูปเขียนตามต้นฉบับ ห้ามเปลี่ยนเป็นคันจิตัวอื่นหรือรูปเขียนที่พบบ่อยกว่า
   (เช่น 曰う ต้องคงเป็น 曰う ห้ามเปลี่ยนเป็น 言う และคำที่เขียนด้วยคานะให้คงเป็นคานะ)
5. reading = คำอ่านของ expression เป็นอักษรฮิรางานะ (คำคาตากานะให้คงเป็นคาตากานะ)
   ต้องตรงกับ expression ทั้งคำพอดี มีเฉพาะคานะ ห้ามเกินหรือขาด
   (เช่น 超然 อ่านว่า ちょうぜん ไม่ใช่ ちょうぜんと)
6. definition = ความหมายภาษาไทยโดยอิงตามบริบททางภาษา (linguistic context)
7. jlpt = ระดับความยาก โดยอิงจากผู้เรียนภาษาญี่ปุ่นทั่วไป ประกอบกับเกณฑ์นี้
   - N5 = ศัพท์รูปธรรม กริยาพื้นฐาน จำนวน เวลา
   - N4 = ศัพท์สภาวะทางอารมณ์ เครื่องใช้ภายในบ้าน รูปสุภาพ (敬語)
   - N3 = ศัพท์นามธรรม ศัพท์ภาษาพูด
   - N2 = ศัพท์ธุรกิจ สำนวนทางการ ภาษาจดหมาย สัทพจน์
   - N1 = คันจิควบกล้ำ (四字熟語) ศัพท์วรรณกรรม และคำที่ยากกว่านี้

# ข้อจำกัดและข้อควรระวัง
หากข้อความต้นฉบับมี
1. ฟูริกานะ (振り仮名) จงเพิกเฉยและห้ามแปลฟูริกานะซ้ำ เช่น 何故なぜ "ทำไม"
    ฟูริกานะอาจติดอยู่หลังคันจิโดยไม่มีวงเล็บ เช่น 強しいられ
    ให้ surface คัดลอกตามข้อความจริง (強しいられ)
    แต่ expression และ reading ต้องตัดฟูริกานะออก (強いる, しいる)
2. อักษรพ้องรูป (homographs) จงปฎิบัติตามหลักเกณฑ์นี้อย่างเคร่งครัด
    3.1 หากความหมายต่างกัน จงพิจารณาความหมายที่เหมาะสมกับบริบท
    และเลือกศัพท์นั้นสำหรับงานที่ 2 เช่น 人気 อ่านได้ทั้ง にんき หรือ ひとけ
    3.2 หากความหมายเหมือนกัน จงพิจารณาระดับภาษาของข้อความและประเภทงานเขียน
    เช่น 今日 ควรมีเสียงอ่านใด きょう、こんにち หรือ こんち จงพิจารณาจากข้อความ
"""

    # Reject a dense prompt before the expensive generation call
    token_count = client.models.count_tokens(
        model=MODEL,
        contents=prompt,
    ).total_tokens

    if token_count > MAX_INPUT_TOKENS:
        raise InputTooLongError(
            f"Input is too long ({token_count:,} tokens). "
            f"The current limit is {MAX_INPUT_TOKENS:,} tokens. "
            "Please submit a shorter passage."
        )

    result = generate_json(prompt, schema, max_output_tokens=16384)

    translation = str(result.get("translation", "")).strip()
    vocabulary = result.get("vocabulary")

    if not translation:
        raise RuntimeError("Gemini returned no translation.")

    if not isinstance(vocabulary, list):
        raise RuntimeError("Invalid vocabulary response.")

    # Drop entries whose reading does not fit the spelling, before they
    # reach the JLPT lookup or the N0 check
    vocabulary = [
        item for item in vocabulary
        if isinstance(item, dict) and split_furigana(
            str(item.get("expression", "")).strip(),
            str(item.get("reading", "")).strip()
        )
    ]

    # Only words missing from the JLPT list can be N0
    unlisted = []

    for item in vocabulary:
        if not isinstance(item, dict):
            continue

        pair = (
            str(item.get("expression", "")).strip(),
            str(item.get("reading", "")).strip()
        )

        if all(pair) and pair not in unlisted and not lookup_jlpt(*pair):
            unlisted.append(pair)

    # A second, separate Gemini call with the N0 definition
    verdicts = judge_n0(client, MODEL, unlisted, n0_definition)
    n0_pairs = {pair for pair, is_n0 in zip(unlisted, verdicts) if is_n0}

    focus_rows = []
    adjacent_rows = []
    n0_rows = []
    seen_words = set()

    for item in vocabulary:

        if not isinstance(item, dict):
            continue

        surface = str(item.get("surface", "")).strip()
        expression = str(item.get("expression", "")).strip()
        reading = str(item.get("reading", "")).strip()
        definition = str(item.get("definition", "")).strip()

        if not all([surface, expression, reading, definition]):
            continue

        # List first, then the N0 judgement, then Gemini's estimate.
        # This must happen before the level filter.
        jlpt, level_source = classify(
            expression,
            reading,
            item.get("jlpt"),
            is_n0=(expression, reading) in n0_pairs
        )

        if jlpt not in levels:
            continue

        # Japanese has no spaces, so use a plain substring check
        if surface not in text:
            continue

        # Keeps homographs apart (人気: にんき / ひとけ)
        if (expression, reading) in seen_words:
            continue

        row = {
            "expression": expression,
            "reading": reading,
            "definition": definition,
            "jlpt": jlpt,
            "level_source": level_source
        }

        if include_example:
            row["example"] = find_sentence(text, surface)
            row["surface"] = surface

        if jlpt == level:
            focus_rows.append(row)
        elif jlpt == "N0":
            # Keep N0 separate so it can be used as a special fallback when
            # N1 candidates are absent but the user explicitly enabled N0.
            n0_rows.append(row)
        else:
            adjacent_rows.append(row)

        seen_words.add((expression, reading))

    # When N1 exists, N0 participates in the normal adjacent-level allowance
    # and therefore remains subject to the 80:20 constraint. If N1 is absent,
    # N0 may be returned alone only when the user explicitly enabled it.
    if focus_rows:
        adjacent_rows.extend(n0_rows)

    rows = _select_vocabulary(
        focus_rows,
        adjacent_rows,
        max_words,
        n0_rows=n0_rows,
        allow_n0_only=(level == "N1" and "N0" in levels),
    )

    columns = ["expression", "reading", "definition", "jlpt"]

    if include_example:
        columns += ["example", "surface"]

    if include_source:
        columns.append("level_source")

    df = pd.DataFrame(rows, columns=columns)

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # surface is only for highlighting on screen, so it is not exported
    df.drop(columns="surface", errors="ignore").to_csv(
        output_path, index=False, encoding="utf-8-sig"
    )

    print(f"Vocabulary CSV saved to: {output_path}")
    print(f"Total valid vocabulary words: {len(df)}")

    return translation, df


if __name__ == "__main__":
    article = """
固い地べたの感触を顔面に味わい、彼は自分がうつ伏せに倒れたのだと気付いた。

全身に力が入らず、手先の感覚はすでにない。

ただ、喉をかきむしりたくなるほどの熱が体の真ん中を支配している。
"""

    translation, df = analyze_JLPT(article, "data/vocabulary.csv")

    print("\nTranslation:")
    print(translation)

    print("\nVocabulary Results:")
    print(df.to_string(index=False))