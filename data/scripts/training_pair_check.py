"""Can each model reproduce its own training targets? (ADR-034 'learned' mark)

uv run python data/scripts/training_pair_check.py --out DIR MODEL [MODEL ...]

Samples the training split (seeded), asks each model for the last turn, and
counts exact matches. Replies are saved per model in DIR and reused on rerun.
"""

import argparse
import difflib
import json
import random
import sys
import tomllib
import urllib.request
from collections import defaultdict
from pathlib import Path

from codereview.transform_eval import normalize_output

sys.path.insert(0, "docker/qlora-runpod")
from train_qlora import load_pairs, split_holdout

LIMITS = {"transform": 30, "review": 30}  # every other group: 20
TEXT_GROUPS = ("review", "chat")

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("models", nargs="+")
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--url", default="http://workhorse:11434/api/chat")
args = parser.parse_args()

cfg = tomllib.loads(Path("configs/qlora_14b.toml").read_text())
records = load_pairs(Path("data/finetune-run5"))
train, _ = split_holdout(records, cfg["train"]["holdout_fraction"], cfg["run"]["seed"])
groups = defaultdict(list)
for r in train:
    groups[r["meta"].get("rule") or r["shape"]].append(r)
sample = [
    (g, r)
    for g, rs in sorted(groups.items())
    for r in random.Random(0).sample(rs, min(LIMITS.get(g, 20), len(rs)))
]


def norm(group: str, text: str) -> str:
    return text.strip() if group in TEXT_GROUPS else normalize_output(text)


args.out.mkdir(parents=True, exist_ok=True)
for model in args.models:
    path = args.out / f"repro-{model.replace(':', '_').replace('/', '_')}.jsonl"
    rows = [json.loads(line) for line in path.open()] if path.exists() else []
    with path.open("a") as f:
        for group, r in sample[len(rows) :]:
            body = {
                "model": model,
                "messages": r["messages"][:-1],
                "stream": False,
                "options": {"temperature": 0, "seed": 42, "num_ctx": 16384, "num_predict": 4096},
            }
            request = urllib.request.Request(
                args.url, json.dumps(body).encode(), {"Content-Type": "application/json"}
            )
            reply = json.load(urllib.request.urlopen(request, timeout=600))["message"]["content"]
            rows.append({"group": group, "out": reply, "target": r["messages"][-1]["content"]})
            f.write(json.dumps(rows[-1]) + "\n")
            f.flush()
    # A saved file from another sample would score silently wrong.
    assert [x["target"] for x in rows] == [r["messages"][-1]["content"] for _, r in sample]

    print(model)
    edits = [0, 0]
    for group in sorted(groups):
        rs = [x for x in rows if x["group"] == group]
        pairs = [(norm(group, x["out"]), norm(group, x["target"])) for x in rs]
        exact = sum(a == b for a, b in pairs)
        sim = sum(difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() for a, b in pairs)
        print(f"  {group}: {exact}/{len(rs)} exact, similarity {sim / len(rs):.3f}")
        if group not in (*TEXT_GROUPS, "decline"):
            edits = [edits[0] + exact, edits[1] + len(rs)]
    print(f"  code edits: {edits[0]}/{edits[1]} exact")
