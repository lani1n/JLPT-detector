import json
from pathlib import Path
from google.genai import types


DEFINITION_PATH = Path(__file__).parent / "dataset" / "n0_definition.txt"

BATCH_SIZE = 60

SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {"id": {"type": "STRING"}, "n0": {"type": "BOOLEAN"}},
        "required": ["id", "n0"],
    },
}


def load_definition(path=DEFINITION_PATH):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"N0 definition not found: {path}")

    return path.read_text(encoding="utf-8-sig")


def judge_n0(client, model, pairs, definition=None):
    """
    pairs   : list of (expression, reading)
    returns : list of True/False in the same order
    """
    if definition is None:
        definition = load_definition()

    answers = {}

    for start in range(0, len(pairs), BATCH_SIZE):
        words = "\n".join(
            f"{number}\t{expression}\t{reading}"
            for number, (expression, reading) in enumerate(
                pairs[start:start + BATCH_SIZE], start + 1
            )
        )

        response = client.models.generate_content(
            model=model,
            contents=f"{definition}\n\nFor every word below (id, spelling, "
                     f"reading), decide whether it is N0 as spelled.\n\n{words}",
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_json_schema=SCHEMA,
                temperature=0,
                max_output_tokens=8192,
            ),
        )

        try:
            for item in json.loads(response.text):
                answers[str(item["id"])] = bool(item["n0"])
        except (TypeError, KeyError, json.JSONDecodeError) as error:
            raise RuntimeError("Invalid N0 response from Gemini.") from error

    ids = [str(number) for number in range(1, len(pairs) + 1)]

    if any(i not in answers for i in ids):
        raise RuntimeError("Gemini skipped some words in the N0 check.")

    return [answers[i] for i in ids]
