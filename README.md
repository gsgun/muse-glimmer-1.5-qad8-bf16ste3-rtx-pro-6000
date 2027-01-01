# Muse-Glimmer-1.5-30B-DERISKED QAD8 — Basalt fork on RTX PRO 6000 Blackwell

![Muse-Glimmer-1.5-30B QAD8-BF16STE4-v2 on RTX PRO 6000 Blackwell](banner.webp)

**Production (2027-01-01): STE4-v2** — 300-step STE LoRA-QAT requant with static
`input_scale` activation scales, promoted to orion `:8888`. It is the current
resident. The STE3 and STE4 packs are retained as rollback / history.

**Model card / HF repo (all variants, one consolidated repo):**
https://huggingface.co/gsgun/Muse-Glimmer-1.5-30B-DERISKED-QAD8-BF16STE3-Basalt

| Pack | S4 gate (n=4136, vs STE fp16 ref) | S5 solo-GPU (:8891, RTX PRO 6000) |
|---|---|---|
| `Muse-Glimmer-1.5-30B-DERISKED-QAD8-BF16STE3.basalt` | KLD 0.01916, top-1 0.9265 | C1 197.5 tok/s, C12 med 53.0, 4k prefill 14,468, dFlash tau — |
| `Muse-Glimmer-1.5-30B-DERISKED-QAD8-BF16STE4.basalt` | KLD 0.01740, top-1 0.9258 | C1 210.8 tok/s, C12 med 63.9, 4k prefill 16,032, tau 0.525 |
| **`Muse-Glimmer-1.5-30B-DERISKED-QAD8-BF16STE4.basalt` (v2, static input_scale)** | **KLD 0.01740, top-1 0.9258** | **C1 212.2 tok/s, C12 med 66.6 / agg 592.4, 4k prefill 16,201, tau 0.517** |

The v2 pack adds the release's static activation scales (`<blk>.ffn_{gate,down}.input_scale`, 104 tensors): the prompt path rounds the MLP input once with the static scale instead of per-token amax. S4 KLD for v2 is identical to STE4 (0.01740) — the static scales only change prefill rounding; the S5 gain is prefill throughput.

Blackfrost-Research `Muse-Glimmer-1.5-30B-DERISKED` re-encoded into the
**QAD8** Basalt pack layout — quantization-aware-distilled NVFP4 weight
caches over retained BF16 masters, straight-through-estimator (STE)
rounding, FP8 KV — served by the **Basalt fork** on a single **NVIDIA RTX
PRO 6000 Blackwell 96 GB (`sm_120`)**, Windows 11 / WSL2, with DFlash
speculative drafting (`--spec 16`) and vision.

> **What QAD8 is:** the STE re-encode family of the derisked checkpoint's
> NVFP4 caches. The pack converter's E2M1 rounding is bit-exact STE
> (strict-`>` ties + divide-by-2 exponent scaling); the previous
> ties-even+reciprocal kernel measured **6.5x the KLD**. BF16 masters are
> retained in the pack; FP4 caches are hot-grid-only with per-`Mat` MXFP8
> dispatch in decode/prompt (no `BASALT_QAD8_MX8_TENSORS` profile).

## Pack geometry

| | |
|---|---|
| Pack files | `Muse-Glimmer-1.5-30B-DERISKED-QAD8-BF16STE4.basalt` (v2, production) / `...BF16STE4.basalt` (STE4) / `...BF16STE3.basalt` (STE3, rollback) — all in the parent HF repo above |
| Layers / dims | 52 L, E 6656, 32 Q + 2 KV heads (hd 128), ff 19968 |
| Draft spec | DFlash 5×16 head, `--spec 16` window, batch-tapered in-engine |
| Context | 1,048,576-token pack / 393,216 served |
| KV | FP8 (`--kv int8`), pool 2,621,440 tokens elastic |
| GPU placement | 16.3 GiB weights placed on GPU; KV pool 18.21 GiB held from start, elastic to 33.26 GiB (4,718,592 positions @6.9 KiB); co-resident with MedGemma :8894, >=15 GiB free VRAM maintained |

## Quality gate (n=4136-prompt harness, vs STE fp16 reference)

| Arm | KLD | Top-1 match |
|---|---|---|
| STE reference (ste_ref) | 0.01755 | — |
| STE3 pack | 0.01916 | 0.9265 |
| STE4 pack | 0.01740 | 0.9258 |
| **STE4-v2 pack (production)** | **0.01740** | **0.9258** |

STE4 training final EVAL (nvfp4): KLD 0.01151 / top-1 0.9234.

Raw STE3 gate: [`MEASURED/qad8-rule1-ste3-v3.json`](MEASURED/qad8-rule1-ste3-v3.json).
S4/S5 raw artifacts for STE4 / STE4-v2 were session-generated on orion and
were not archived in this repo — the tables above are the record.

## Measured performance

GPU: 1× RTX PRO 6000 Blackwell Workstation 96 GiB, `sm_120`, driver 621.14.
**Sampler for every number: greedy, temperature unset (server default), the
repo's `legbench.py` harness, dedicated solo-GPU legs (residents stopped),
warm engine, prefix cache warm.** C1 = single stream; C12 = 12 concurrent
slots; prefill = 3929-token prompt, server-reported tok/s.

| Engine arm (fork commit) | 4k prefill tok/s | C1 tok/s | C12 med / agg tok/s | Draft acc |
|---|---|---|---|---|
| Baseline `e3f5ce4` | 14 468 | 197.5 | 49.7 / 501.4 | 0.147 |
| + P0 spec-taper OFF `e8ad414` | 14 689 | 197.1 | 55.5 / 545.8 | 0.158 |
| + P0 spec-taper ON `e8ad414` | 14 778 | **210.9** | 56.6 / 580.3 | 0.135 |
| + P1 fused SwiGLU+FP4 `ae680fc` | **15 391 / 15 011** (2 legs) | 205.8 / 192.9 | 40.7 / 427.8, 64.0 / 645.9 | 0.127 / 0.131 |

Headlines, same-harness A/B:

- **P0 batch-aware spec taper** (`BASALT_QAD8_SPEC_TAPER`, on by default):
  1–2 slots keep the full 16 draft window, 3–7 cap at 6, ≥8 run one row a
  slot. C1 +6.8% vs baseline (210.9 vs 197.5) and the C12 per-slot spread
  tightens (48.6–65.6 vs 41.0–64.9 min/max across arms).
- **P1 fused SwiGLU+NVFP4 quantize** (prompt MLP): one pass computes
  silu(g)*u in shared memory and emits NVFP4 codes + scales directly — the
  fp32 `h` tensor never round-trips HBM. **Bitwise-identical** to the two-kernel
  path (parity binary in the fork, `fp4_dense_tma_test`: "bitwise
  swiglu_scaled+quantize's"). Prefill **+6.4% vs baseline** (15 391 vs
  14 468), +4.1% on top of P0.
- C1/C12 on the P1 legs sit inside the run-to-run noise band of P0 (the C12
  per-slot distribution on this engine is wide and bimodal across legs —
  treat single-leg C12 deltas under ~15% as noise; the P1 arms above are
  exactly that).

Every cell above is a full `legbench` leg (raw JSONs in
[`MEASURED/`](MEASURED/)); none are single-pass estimates. Decode-side
kernel study: the wgemm NVFP4 path already runs at the memory roof
(1.5–1.8 TB/s) for T=1..64, and an A4W4 decode down-leg measured *slower*
than the shipped bf16 path at T=16 (62 vs 47 us) — no decode epilogue change
shipped. Amax profile for any future static-scale work:
[`MEASURED/qad8-amax-profile.json`](MEASURED/qad8-amax-profile.json) (52×
top/bottom spread, layers 4/6/3/2/0 dominate).

## Variant history

- **STE3** — original QAD8-BF16STE3 pack (48,032,423,764 bytes). S4 KLD 0.01916 / top-1 0.9265. Retained as rollback.
- **STE4** — 300-step cosine-LR STE LoRA-QAT on Glimmer-1.5-30B-DERISKED (final EVAL nvfp4 KLD 0.01151 / top-1 0.9234). S4 KLD 0.01740 / top-1 0.9258. Promoted to production 2027-01-01, then superseded by v2.
- **STE4-v2** — STE4 + static `input_scale` activation scales (104 tensors). S4 KLD identical to STE4 (0.01740); S5 solo-GPU C1 212.2 / C12 med 66.6 / agg 592.4 / 4k prefill 16,201 / tau 0.517. Production since 2027-01-01.

Requant policy: all Muse-Glimmer QAD8 requants are consolidated in the parent HF repo — one repo, one pack file per variant. Do not create a new per-variant repo.

## Engine build

- Production build: basalt v0.12.0 rebase HEAD `48948540` + input_scale pack/model patches, bin md5 `bdf4df3ad8b3dc769bdc09972f571a75`.
- Rollback binary: `bin/basalt-ec4de553/p1` only.
- The stock release engine (v0.11.0 and v0.12.0 alike) lacks the qad8 hot-grid pack path and fails at load. `--python <venv>/bin/python3` must be the LAST argument.

## Deploy (orion, WSL2)

```bash
git clone https://github.com/gsgun/muse-glimmer-1.5-qad8-bf16ste3-rtx-pro-6000.git
cd muse-glimmer-1.5-qad8-bf16ste3-rtx-pro-6000
./start.sh          # PORT=8888 CONTEXT=393216 PARALLEL=12 — mirrors the prod systemd unit, STE4-v2 pack
```

Production runs as the systemd user unit `basalt-muse-glimmer`
(`ExecStart` in `AGENT-BUILD-NOTES.md`), serving the STE4-v2 pack.

## KV pool sizing (different GPU, different pool)

The pack is KV-agnostic — the KV pool is a **runtime serve flag** (`--kv-pool`),
not a property of the pack. No new pack, re-encode, or HF upload is needed to
change it; set `KV_POOL` at server start and restart:

| `KV_POOL` | FP8 KV footprint |
|---|---|
| 2,621,440 | 18.21 GiB (production default, RTX PRO 6000 96 GiB) |
| 1,048,576 | 7.29 GiB (fits a 24 GiB GPU) |
| 524,288 | 3.65 GiB (small-GPU / low-parallelism) |
| 131,072 | 0.91 GiB (single-stream / smoke tests) |

`./scripts/size-kv-pool.sh [gpu]` computes the largest pool that fits the GPU's
free VRAM after a 17 GiB weights floor (16.3 GiB actual placement + margin) and
1.5 GiB serve reserve. It refuses when the pack doesn't fit at any pool size. Reducing `--max-context` and
`--max-running` (via `CONTEXT`/`PARALLEL`) is the other half of small-GPU
tuning — the pool alone doesn't cap how much a single request can hold.

## Files

- `AGENT-BUILD-NOTES.md` — machine contract, fork build, unit file, bench protocol, gates
- `start.sh` — env-default launcher mirroring the prod unit (STE4-v2 pack)
- `scripts/size-kv-pool.sh` — compute a safe `--kv-pool` for your GPU
- `MEASURED/` — raw bench JSONs (legs, quality gate, amax profile)
- `reproduce/` — per-variant manifests: STE3 (`reproduce.json`, `SHA256SUMS`) and STE4-v2 (`reproduce-ste4-v2.json`, `SHA256SUMS-ste4-v2`)
- `LICENSE` / `NOTICE.md` — Apache-2.0; Blackfrost-Research + Basalt attributions

by GSGun — QAD8 re-encode of Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED (Apache-2.0) · Basalt fork
