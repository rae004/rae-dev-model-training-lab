"""ADR-034 pre-run check: the template TRL swaps in to mask the loss must
tokenize exactly like the base one, and every example must keep answer tokens.

Needs the training stack's tokenizer libraries, which the lockfile leaves out:
uv run --with trl==1.19.0 --with transformers==5.24.1 python data/scripts/check_training_template.py
"""

import sys
import tomllib
from pathlib import Path

from transformers import AutoTokenizer
from trl.chat_template_utils import get_training_chat_template

sys.path.insert(0, "docker/qlora-runpod")
from train_qlora import load_pairs, split_holdout

cfg = tomllib.loads(Path("configs/qlora_14b_run6.toml").read_text())
tokenizer = AutoTokenizer.from_pretrained(cfg["run"]["base_model"])
base = tokenizer.chat_template
patched = get_training_chat_template(tokenizer)
assert patched, "TRL has no training template for this tokenizer"

records = load_pairs(Path("data/finetune-run5"))
train, _ = split_holdout(records, cfg["train"]["holdout_fraction"], cfg["run"]["seed"])
for record in train:
    encoded = {}
    for template in (base, patched):
        tokenizer.chat_template = template
        encoded[template] = tokenizer.apply_chat_template(
            record["messages"],
            return_dict=True,
            return_assistant_tokens_mask=template == patched,
        )
    assert encoded[base]["input_ids"] == encoded[patched]["input_ids"], "token ids differ"
    mask = encoded[patched]["assistant_masks"][: cfg["train"]["sequence_length"]]
    assert any(mask), "example has no answer tokens after truncation"
print(f"ok: {len(train)} examples, identical token ids, all keep answer tokens")
