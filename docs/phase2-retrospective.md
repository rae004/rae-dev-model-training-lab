# Phase 2 Retrospective — the fine-tune that didn't promote

Written 2026-11-28, closing #70. Phase 2 ends here: the promotion
gates were not met, no `rae-agent:v1` ships, and the workhorse keeps
serving stock `qwen2.5-coder` with a system prompt. This note records
what was built, what the two runs showed, what it cost, and what we
learned — which, for a learning-first project, is the deliverable.

## The goal

Fine-tune `qwen2.5-coder:7b` (QLoRA, ADR-025) on a generated dataset
(ADR-029) into a model that reviews and transforms code the way the
owner would — and promote it to `rae-agent:v1` only if it beat stock
on the ADR-030 gate battery. The gates existed precisely so that a
model that *feels* fine-tuned but isn't better would not ship. They
did their job.

## What was built (all of it keeps)

- **Dataset pipeline** (`finetune_*` modules): mines single-file
  commits, injects philosophy-rule mutations with pristine ground
  truth, derives declines, has a teacher model (DeepSeek-V3.2 via
  OpenRouter) write specs/reviews/chat text — never code. Seeded,
  gated, deduped, reported. Two datasets shipped: `m10-run3`
  (1,186 pairs) and `m10-run4` (1,180 pairs, ADR-031 composition).
- **Hands-off training container** (`docker/qlora-runpod/`): a RunPod
  pod that trains, quantizes, uploads adapter + GGUF +
  `trainer_state.json` to HF Hub, then stops itself (proven twice).
  ~55 min and ~$2 per full A100 run.
- **Eval battery** (ADR-030): mechanical transform harness (22
  hand-authored cases), the M8 review harness (11 cases, strict +
  severity-only F1), tool-calling smoke (10 prompts), owner chat
  review. Fixed seeds; reports in `docs/evals/`.
- **Serving deploy pattern** (SETUP.md): HF download → clone the
  stock Modelfile → swap FROM → `ollama create`, so a candidate
  differs from stock by exactly its weights.

## The two runs

Full detail: `docs/results.md` (M13, M14, and M15 entries);
ADR-028/-029/-030/-031; issues #64–#71.

| surface | run2 (m10-run3) | run3 (m10-run4) | stock-7b | gate |
| --- | --- | --- | --- | --- |
| transform | 17/22 | 17/22 | 17/22 | FAIL both — three-way tie |
| review strict F1 / verdict acc | 0.455 / 0.818 | 0.364 / 0.727 | 0.273 / 0.727 | run2 PASS, run3 regressed |
| tool-smoke | 10/10 | 10/10 | 10/10 | PASS both |
| chat (owner) | fail with notes | fail | — | fail both |

Both runs fail the *identical five* transform cases stock fails —
`decline-no-dead-code` and four `philosophy_anchor` cases. run3 was
the ADR-031 experiment: triple the philosophy-rule pairs (13% → 42%
of the dataset) and ground the teacher in the owner's written
philosophy (`docs/rae-context/`). It moved nothing on its target and
gave back about half of run2's review gain.

**run2 (`rae004/qlora-run2`) is the Phase 2 artifact of record** —
the best candidate produced, unpromoted.

## What it cost

- Rented GPU, entire campaign: **$11.65** (M12 smoke day $1.01, M13
  day $8.58, run3 $2.07). ADR-025's $3–10/run band held; most of the
  M13 day bought infrastructure debugging, not training.
- Teacher API (OpenRouter): small single-digit dollars per dataset
  build; not separately metered in this repo's records.
- The expensive failures were ops, not ML: a wrong self-stop
  hostname restart-looped run2 into three paid retrains; a
  `-march=native` quantize binary SIGILLed on a different host CPU.
  Each is fixed in the committed image and documented in results.md.

## What we learned

1. **Loss measures nothing we promote on.** eval_loss landed at
   0.3463 (run2) and 0.3447 (run3) — indistinguishable — while the
   behavioral gates moved sideways and down. Only the harness saw it.
2. **Structure transfers; knowledge and judgment don't.** The most
   format-shaped surface (review JSON) improved most; tool-calling
   survived untouched; the actual targets — philosophy behaviors and
   closed-book repo knowledge — never moved.
3. **Volume was not the lever.** Tripling the philosophy pairs left
   the same five cases failing, case for case. The scripted mutation
   pairs teach a *template*, and the eval cases aren't template
   instances. The bottleneck is pair shape (surface variety,
   adversarial forms), not pair count.
4. **Concentration isn't free.** What the philosophy slice gained in
   share, the review slice lost in coverage — and review was the one
   surface that had genuinely improved. (Small-N caveat: 11 cases.)
5. **Train-serve mismatch is fatal for knowledge.** Chat pairs
   trained bare question → answer; the context went only to the
   teacher. A model can't learn facts it never saw — it learned to
   answer *confidently without them*, confabulating in run2 and
   flatly denying in run3.
6. **Verify endpoints against reality, not documentation memory.**
   The self-stop saga (`rest.runpod.io` NXDOMAIN) cost more than any
   training decision. The fixes that stay: never exit on a pod,
   belt-and-suspenders runtime caps, artifacts upload before the
   endgame, metrics ride with the artifact.
7. **A fixed, hand-authored eval set is what made all of this
   visible.** "Identical five failures across three models" is a
   sentence you can only say with seeds and committed reports.

## Levers not pulled

Recorded for whoever (probably us) picks this up later; each was out
of M15's one-iteration budget:

- **Harder philosophy pairs**: vary the mutation surface forms,
  generate adversarial near-misses, target the five failing cases'
  categories specifically.
- **Context at train time**: give chat/review pairs the same context
  the serve-time caller will provide (or add retrieval at serve
  time) so repo knowledge has somewhere to live.
- **A bigger student**: stock-32b already scores 20/22 on the
  transform set; a 14B QLoRA is the cheap middle. Doubles training
  cost; workhorse serving (24 GB) fits it quantized.
- **Accept the ceiling**: stock + system prompt remains a strong
  baseline that every candidate must beat. It is still the champion.

## Verdict

Phase 2 closes **unmet but solvent**: no promoted model, a reusable
training/eval stack, a $12 GPU bill, and falsified hypotheses that
are worth more than a lucky pass would have been. The next attempt —
if there is one — starts from lesson 3 and 5, not from more epochs.
