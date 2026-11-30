# Phase 3 Retrospective — the fine-tune the student had outgrown

Written 2026-11-30, closing #110. Phase 3 ends here: run5 tied stock
on every mechanical gate and failed the chat review, no promotion, and
the serving default becomes stock `qwen2.5-coder:14b` with callers
supplying context in the prompt. One run, one week, $3.66 — and the
cleanest falsification this project has produced.

## The goal

Move up to a 14B student (`Qwen/Qwen2.5-Coder-14B-Instruct`, ADR-032)
and pull the one dataset lever Phase 2 left on the table: chat pairs
that carry their source context at train time, so train-time formatting
matches a serve-time contract where callers provide context. Promote
only if the candidate beat stock-14b on the ADR-030 battery and
answered grounded where stock answers generically.

## What happened

| gate | bar (stock-14b, M16) | run5 | verdict |
| --- | ---:| ---:| :---:|
| transform | 20/22 | 20/22 (same two failures) | fail (tied, had to beat) |
| review strict F1 / verdict | 0.652 / 0.909 | 0.652 / 0.909 | pass (not regressed) |
| tool-smoke | 10/10 | 10/10 | pass |
| chat (owner review) | — | stock register, no repo knowledge | fail |

The battery reports were byte-identical to stock's except a single
review cell. A temp-0 A/B showed run5's answer to a trained-format
`SOURCE MATERIAL:` prompt is token-identical to stock-14b's. Nothing
malfunctioned: the adapter carried normal signal (L2 47.5/672 tensors,
proportionally equal to run2/run3), the merge is provably in the GGUF,
the dataset was built to spec (227/227 context-bearing chat pairs).
The fine-tune no-opped because there was nothing left to teach.

## What was built (keeps)

- **The measure-stock-first pattern** (M16): a $0 baseline battery
  against the proposed student *before* any training dollar. It set
  the bar, and in hindsight it predicted the outcome — stock-14b
  already beat everything Phase 2 produced.
- **Context-bearing chat serialization** (`chat_record(context=...)`,
  ADR-032): train-time formatting now matches the serve-time contract.
  Keeps regardless — it is the correct shape if chat pairs are ever
  trained again.
- **14B training config + preflight** (`configs/qlora_14b.toml`,
  150 GB disk / A100-only / batch 2×16 deltas): a 14B QLoRA run is
  now a solved, ~78-minute, hands-off operation (self-stop 3-for-3).
- **No-op diagnostics**: byte-identical eval reports → temp-0 A/B on
  trained-format prompts + adapter-norm comparison against prior runs.
  Cheap, decisive, reusable.

## Costs

| item | cost |
| --- | ---:|
| M16 stock-14b baseline | $0.00 |
| M18 run5 (A100 80 GB SXM, billed to 2026-11-29 UTC) | **$3.66** |
| **Phase 3 total** | **$3.66** |

The same-day CSV read $1.72; the balance posted overnight. That is
now 2-for-2 on late postings (M13's +$0.33) — **final costs come from
a next-day CSV**, never the day's own pull. Project rented-GPU total
across Phases 2–3: **$15.32**.

## Lessons

1. **Model capacity was not the lever either.** Phase 2 falsified
   volume; Phase 3 falsified size. A stronger student closes the gap
   from the other side: the 14B already sits at the quality ceiling
   of a teacher-built dataset, so the data taught it nothing. The
   binding constraint is, and has always been, the data.
2. **Don't train what prompting already does.** Context-in-prompt is
   in-context learning; stock-14b answers grounded from
   `SOURCE MATERIAL:` for free. The ADR-032 hypothesis assumed a gap
   that didn't exist. Check the stock model's behavior on the exact
   trained format before training for it.
3. **A tie is a finding, not a null.** run5 proved the pipeline
   (train → merge → quantize → serve) faithful end to end at 14B, and
   proved the no-op was real, not a bug. That certainty cost $3.66.
4. **The fine-tune path is exhausted at this data scale** — ADR-032's
   own failure clause, now fired. ~1,200 teacher-written pairs cannot
   move a 14B that matches the teacher. The next lever is more and
   harder data: real owner-authored reviews, harder philosophy cases,
   knowledge-bearing pairs at a different scale.

## Verdict

Gates unmet, cleanly. `rae004/qlora-run5` is the Phase 3 artifact of
record, unpromoted. Serving default: stock `qwen2.5-coder:14b` with
callers supplying context. Phase 4, if it runs, is a data-gathering
phase — the model and pipeline are waiting on the corpus, not the
other way around.
