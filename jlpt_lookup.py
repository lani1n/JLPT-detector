import json
from functools import lru_cache
from pathlib import Path


# Ordered from easiest to hardest. N0 is unofficial.
JLPT_LEVELS = ["N5", "N4", "N3", "N2", "N1", "N0"]

# Relative to this file, so it works from any working directory
JLPT_PATH = Path(__file__).parent / "dataset" / "jlpt.json"


@lru_cache(maxsize=1)
def load_jlpt_db():
    """Load the JSON once and cache it for subsequent lookups."""
    if not JLPT_PATH.is_file():
        raise FileNotFoundError(f"JLPT dataset not found: {JLPT_PATH}")

    with JLPT_PATH.open("r", encoding="utf-8-sig") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("jlpt.json must contain a JSON object at its root.")

    return data


def load_data():
    """Load the list now, to fail before calling Gemini if it is missing."""
    load_jlpt_db()


def lookup_jlpt(expression, reading):
    """Return the listed level of (dictionary form, reading), or None.

    Both must match, so homographs are kept apart (銅: どう / あかがね).
    A pair listed at two levels takes the easier one (作る: N5 and N2).
    """
    levels = [
        item["level"]
        for item in load_jlpt_db().get(expression, [])
        if item.get("reading") == reading
        and item.get("level") in (1, 2, 3, 4, 5)
    ]

    return f"N{max(levels)}" if levels else None


def classify(expression, reading, estimate, is_n0=False):
    """Return (level, source). Unofficial N0 needs a positive judgement.

    1. list     : the pair is in the JLPT list (never overridden)
    2. n0_judge : unlisted and judged N0 (see n0_judge.py)
    3. estimate : otherwise, Gemini's N5-N1 estimate
    """
    listed_level = lookup_jlpt(expression, reading)

    if listed_level:
        return listed_level, "list"

    if is_n0:
        return "N0", "n0_judge"

    return estimate, "estimate"


def allowed_levels(focus_level, include_n0=False, include_adjacent=True):
    """Return permitted levels around the learner's focus level.

    The selected level is always the focus. If include_adjacent is True,
    include at most one official JLPT level on either side. N0 is separate
    from the official levels and may only be added when the focus is N1.
    """
    official_levels = JLPT_LEVELS[:-1]

    if focus_level not in official_levels:
        raise ValueError(f"focus_level must be one of {official_levels}.")

    if include_n0 and focus_level != "N1":
        raise ValueError("N0 can only be included when focus_level='N1'.")

    index = official_levels.index(focus_level)

    if include_adjacent:
        start = max(0, index - 1)
        end = min(len(official_levels), index + 2)
        levels = official_levels[start:end]
    else:
        levels = [focus_level]

    if include_n0:
        levels.append("N0")

    return levels


if __name__ == "__main__":
    examples = [
        ("銅", "あかがね"),
        ("銅", "どう"),
        ("人気", "にんき"),
        ("人気", "ひとけ"),
        ("明白", "あからさま"),
        ("作る", "つくる"),
        ("曰う", "いう"),
    ]

    for expression, reading in examples:
        level = lookup_jlpt(expression, reading) or "not listed"
        print(f"{expression} ({reading}): {level}")

    print("\nN3 centered range:", allowed_levels("N3"))
    print("N3 focus only:", allowed_levels("N3", include_adjacent=False))
    print("N1 with N0:", allowed_levels("N1", include_n0=True))
