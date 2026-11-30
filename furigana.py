import re


# ヵ and ヶ are left out: they are read like kanji (一ヶ月: いっかげつ)
KANA = "ぁ-ゖゝゞァ-ヴヷ-ヺーヽヾ"
KANA_RUN = re.compile(f"([{KANA}]+)")
READING = re.compile(f"[{KANA}・]+")

TO_HIRAGANA = {code: code - 0x60 for code in range(0x30A1, 0x30F7)}


def split_furigana(expression, reading):
    """Return [(text, furigana or None), ...], or None if they do not match.

    食べる, たべる      -> [("食", "た"), ("べる", None)]
    呼び起こす, よびおこす -> [("呼", "よ"), ("び", None),
                          ("起", "お"), ("こす", None)]
    強しいられる, しいられる -> None

    Limit: a word without kana cannot be checked (超然, ちょうぜんと passes).
    """
    if expression == reading and READING.fullmatch(reading):
        return [(expression, None)]

    if not READING.fullmatch(reading):
        return None

    # Odd positions are kana, even positions are everything else
    parts = KANA_RUN.split(expression)
    pattern = "".join(
        re.escape(part.translate(TO_HIRAGANA)) if i % 2
        else "(.+?)" if part
        else ""
        for i, part in enumerate(parts)
    )
    match = re.fullmatch(pattern, reading.translate(TO_HIRAGANA))

    if not match:
        return None

    segments = []
    group = 0

    for i, part in enumerate(parts):
        if not part:
            continue

        if i % 2:
            segments.append((part, None))
        else:
            group += 1
            # Slice the original reading, so its script is unchanged
            segments.append((part, reading[slice(*match.span(group))]))

    return segments
