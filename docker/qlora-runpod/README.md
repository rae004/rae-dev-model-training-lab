# QLoRA training image (ADR-026)

Container-plane workflow for M12/M13. Training deps live here, never in
the shared CPU-only lockfile (CLAUDE.md rule 1 / ADR-003).

## Build + publish (on command)

```bash
SHA=$(git rev-parse HEAD)   # must be pushed — the image clones it
docker build -f docker/qlora-runpod/Dockerfile --build-arg REPO_SHA=$SHA \
    -t ghcr.io/rae004/rae-dev-model-training-lab-qlora:run-$(date +%Y%m%d)-$(git rev-parse --short HEAD) .
docker push ghcr.io/rae004/rae-dev-model-training-lab-qlora:run-<date>-<short-sha>
```

Pushing needs a GitHub token with `write:packages`
(`gh auth refresh -s write:packages`, then
`gh auth token | docker login ghcr.io -u rae004 --password-stdin`).

## RunPod pod spec (proven on the M12 smoke run, #63; 14B deltas per ADR-032)

- **Image:** the GHCR tag above (~29 GB — allow pull time).
- **Container disk:** **150 GB for the 14B run** (was 80 GB for 7B — the
  bf16 base download, the merged model, and the f16 GGUF are ~28 GB
  *each* at 14B and coexist on disk during export; 80 GB fit 7B with
  ~1 GB to spare, so 14B needs the bump). **No persistent volume** — a
  volume mounts over `/workspace` and buries the baked-in repo.
- **Max runtime:** 4 h (ADR-026; now the backstop behind self-stop.
  14B estimate ~2.5–3 h: ~100 min train at roughly double the 7B's
  29 s/step, plus a heavier merge/convert/upload tail).
- **Secret:** `HF_TOKEN` — HF Hub token with write scope.
- **Env:** `RUN_TAG` (names the artifact repo `rae004/qlora-<RUN_TAG>`)
  and `DEBUG_HOLD=1` (crashed pod holds 2 h for log reading).
  Smoke slice only: `MAX_PAIRS=50`, `MAX_EPOCHS=1` — **drop both for
  the full run.**
- **Entrypoint:** the image CMD runs `train_qlora.py`; artifacts push to
  HF Hub, then the script stops its own pod via RunPod's injected
  pod-scoped `RUNPOD_API_KEY` (success *and* crash — RunPod would
  otherwise restart the container on any exit, forever). The stop call
  (`POST api.runpod.io/v2/pods/{id}/action`, `{"action": "stop"}`) was
  verified live from a pod terminal; it retries on failure, and if it
  still can't land the script idles instead of exiting, so the worst
  case is the max-runtime cap, never a retrain loop.

## Full run (Phase 3: M18; Phase 2 history: M13, #64/#65)

Config is `configs/qlora_14b.toml` as committed (the image CMD default
per ADR-032) — 3 epochs, full 1,183-pair m17-run5 dataset (inside
ADR-025's 400–1,200 no-revisit band), seed 20261126, effective batch 32
as per-device 2 × accum 16 (hardware fit for 14B activations; same
optimizer-step count as 7B). The smoke overrides live in pod env, not
the config, so the full run is the same template minus
`MAX_PAIRS`/`MAX_EPOCHS`. A Phase 2 (7B) rerun is the same image with
the command overridden to `--config configs/qlora_baseline.toml`.

Preflight, in order:

1. Build + push a fresh image from main (`run-<date>-<sha>`); update the
   template's Container Image to it.
2. **Self-stop is live-verified** — the pod-scoped key stopped its own
   pod from the stopcheck pod's terminal (status EXITED). History: the
   first endpoint (`rest.runpod.io`) doesn't exist in DNS, which
   restart-looped run2 through full retrains until the idle-on-failure
   guard landed. Still watch the first run end: pod should stop within
   ~2 min of the final `gguf ->` line; an idling pod bills until the
   4 h max-runtime cap, so stop it manually if you see the idle
   message.
3. **GPU: A100 80 GB only for the 14B run** (~2.5–3 h, ~$4–5). The A40
   fallback is **not safe at 14B**: the merge phase holds a ~28 GB bf16
   model in *system RAM* while the converter subprocess loads its own
   copy, and the A40 tier's ~46 GB RAM OOM-killed exactly this phase at
   7B sizes before the release-first fix — 14B leaves no margin. If
   A100s are out of capacity, wait rather than fall back.
4. Record wall time + cost + metrics in `docs/results.md`.

## run6 (ADR-034)

One run, **$15 cap**, not rerun after a failure without the owner's approval.
Same pod spec as the full run above, except:

- **Image:** built from a main that contains run6's config.
- **Command:** `python docker/qlora-runpod/train_qlora.py --config configs/qlora_14b_run6.toml`
  (the image CMD still runs run5's config).
- **Env:** `RUN_TAG=run6`; no `MAX_PAIRS` / `MAX_EPOCHS`.
- **Max runtime: 9 h** (10 epochs, estimated ~6.5 h). Stop the pod by hand if
  the billed cost nears $15.

Before the pod, on command:

```bash
uv run --with trl==1.19.0 --with transformers==5.24.1 python data/scripts/check_training_template.py
```

After the run, before scoring:

1. `sha256sum` the GGUF. It must not start `31da2fef` (the base-weights export).
2. Load it on workhorse as a candidate tag, then:

```bash
uv run python data/scripts/training_pair_check.py --out <dir> <candidate-tag>
```

Learned means at least 103/129 code edits exact. The rest of the pass marks are
in ADR-034.

## Smoke test (M12, #63 — done)

A40 pod, `MAX_PAIRS=50 MAX_EPOCHS=1`: ~10 min and ~$0.10 per cycle,
$0.96 for the whole seven-deploy campaign. Full post-mortem in
`docs/results.md`.

## Local checks (no GPU)

```bash
docker run --rm <image> python -c "import torch, transformers, peft, trl, bitsandbytes"
docker run --rm -e RUN_TAG=x <image> python docker/qlora-runpod/train_qlora.py --dry-run
```
