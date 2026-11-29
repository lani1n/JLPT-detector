"""
F1 of an N0 definition as judged by Gemini, over several runs.

    python evaluation/evaluate_n0.py --runs 5
    python evaluation/evaluate_n0.py --testset n0_testset_fresh.csv

By default it tests the definition the app uses. --definition takes
another file, e.g. evaluation/n0_definition_v1.txt.

Needs GEMINI_API_KEY in the environment or .streamlit/secrets.toml.
"""
import argparse
import csv
import os
import sys
import tomllib
from pathlib import Path

from google import genai

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from n0_judge import DEFINITION_PATH, judge_n0, load_definition

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

key = os.getenv("GEMINI_API_KEY")
if not key:
    with open(ROOT / ".streamlit" / "secrets.toml", "rb") as file:
        key = tomllib.load(file)["GEMINI_API_KEY"]
client = genai.Client(api_key=key)

parser = argparse.ArgumentParser()
parser.add_argument("--definition", default=str(DEFINITION_PATH))
parser.add_argument("--testset", default="n0_testset_dev.csv")
parser.add_argument("--runs", type=int, default=5)
args = parser.parse_args()

definition = load_definition(args.definition)
with open(HERE / args.testset, encoding="utf-8-sig", newline="") as file:
    rows = list(csv.DictReader(file))

# Gemini sees only spelling and reading, never the answers
pairs = [(r["expression"], r["reading"]) for r in rows]


def judge():
    verdicts = judge_n0(client, MODEL, pairs, definition)
    return {r["id"]: v for r, v in zip(rows, verdicts)}


def score(pred):
    tp = sum(pred[r["id"]] and r["gold_n0"] == "1" for r in rows)
    fp = sum(pred[r["id"]] and r["gold_n0"] == "0" for r in rows)
    fn = sum(not pred[r["id"]] and r["gold_n0"] == "1" for r in rows)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0
    return precision, recall, f1


def show(label, values):
    print("{}: precision={:.3f} recall={:.3f} F1={:.3f}".format(label, *values))


print(f"{MODEL} | {Path(args.definition).name} | {args.testset}")
runs = []
for number in range(1, args.runs + 1):
    runs.append(judge())
    show(f"run {number}", score(runs[-1]))

votes = {r["id"]: sum(run[r["id"]] for run in runs) for r in rows}
show("mean", [sum(v) / len(runs) for v in zip(*map(score, runs))])
show("majority vote", score({i: v * 2 > len(runs) for i, v in votes.items()}))

print("\nShare of N0 words caught, by category")
categories = {}
for r in rows:
    if r["gold_n0"] == "1":
        categories.setdefault(r["category"], []).append(votes[r["id"]])
for name, counts in categories.items():
    print(f"  {sum(counts) / (len(counts) * len(runs)):.0%}  {name}")

output = HERE / "results" / f"{Path(args.definition).stem}_{Path(args.testset).stem}.csv"
output.parent.mkdir(exist_ok=True)
with open(output, "w", encoding="utf-8-sig", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=[*rows[0], "n0_votes", "runs"])
    writer.writeheader()
    for r in rows:
        writer.writerow({**r, "n0_votes": votes[r["id"]], "runs": len(runs)})
print(f"\nPer-word votes saved to results/{output.name}")
