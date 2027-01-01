---
license: apache-2.0
base_model: Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED
base_model_relation: quantized
library_name: basalt
tags:
- muse-glimmer
- basalt
- nvfp4
- qad8
- bf16ste3
- bf16ste4
- input-scale
- rtx-pro-6000
- sm_120
- vision
- dflash
language: en
pipeline_tag: text-generation
---

# Muse-Glimmer-1.5-30B-DERISKED — QAD8 Basalt packs

Requant packs of `Muse-Glimmer-1.5-30B-DERISKED` for the Basalt engine. All
variants live in this single repo; requants consolidate here, one pack file
per variant.

![Muse-Glimmer-1.5-30B QAD8 on RTX PRO 6000 Blackwell](https://raw.githubusercontent.com/gsgun/muse-glimmer-1.5-qad8-bf16ste3-rtx-pro-6000/main/banner.webp)

| pack | S4 gate (n=4136) | top-1 | C1 | C12 med | 4k prefill | dFlash tau |
|---|---|---|---|---|---|---|
| [`Muse-Glimmer-1.5-30B-DERISKED-QAD8-BF16STE3.basalt`](Muse-Glimmer-1.5-30B-DERISKED-QAD8-BF16STE3.basalt) | KLD 0.01916 | 0.9265 | 197.5 tok/s | 53.0 tok/s | 14 468 tok/s | – |
| [`Muse-Glimmer-1.5-30B-DERISKED-QAD8-BF16STE4.basalt`](Muse-Glimmer-1.5-30B-DERISKED-QAD8-BF16STE4.basalt) | KLD 0.01740 | 0.9258 | 210.8 tok/s | 63.9 tok/s | 16 032 tok/s | 0.525 |
| **`Muse-Glimmer-1.5-30B-DERISKED-QAD8-BF16STE4.basalt` (v2, static input_scale) — production** | **KLD 0.01740** | **0.9258** | **212.2 tok/s** | **66.6 tok/s / agg 592.4** | **16 201 tok/s** | **0.517** |

## STE4-v2 (production, 2027-01-01)

300-step cosine-LR STE LoRA-QAT on the BF16 checkpoint, merged and packed
through the QAD8 pipeline
(`bf16 -> merged-bf16-ste4 -> FP4 hot-grid masters + per-matrix FP4 decode
caches`). The v2 pack adds the release's static activation scales
(`<blk>.ffn_{gate,down}.input_scale`, 104 tensors): the prompt path rounds
the MLP input once with the static scale instead of per-token amax.

- train (300 steps): nvfp4 KLD 0.01151 / top-1 0.9234; mxfp8 0.00587 / 0.9384
- S4 gate: ste_ref 0.01755 / packed 0.01740 (packed below its own STE
  reference — cache rounding fully compensated). S4 KLD is identical to the
  non-v2 STE4 pack: static scales only change prefill rounding; the S5 gain
  is prefill throughput.
- S5 solo-GPU (`:8891`, RTX PRO 6000): C1 212.2, C12 median 66.6, 4k prefill
  16 201 tok/s, dFlash tau 0.517
- engine: basalt v0.12.0 rebase, HEAD `48948540` + input_scale pack/model
  patches; production bin md5 `bdf4df3ad8b3dc769bdc09972f571a75`

## Serving (RTX PRO 6000 96 GB)

```bash
basalt serve Muse-Glimmer-1.5-30B-DERISKED-QAD8-BF16STE4.basalt \
  --gpu 0 --kv int8 --max-context 393216 --max-running 12 \
  --kv-pool 2621440 --vram-reserve-mib 1536 \
  --spec 16 --vision dynamic --host 0.0.0.0 --port 8888
```

Keep `--kv int8`: measured KV-fp16 gains only 0.00141 KLD.

## Pack geometry

| | |
|---|---|
| Layout | dual-section: MXFP8 (BF16-equivalent) masters + FP4 (E2M1 + block scales) hot-grid decode caches + drafter/vision/tokenizer |
| Layers / dims | 52 L, E 6656, 32 Q + 2 KV heads (hd 128), ff 19968 |
| Converter rounding | E2M1 bit-exact STE (strict-`>` ties + divide-by-2 exponent scaling); the previous ties-even+reciprocal kernel measured 6.5× the KLD |
| Placement | 16.3 GiB weights on GPU (hot-grid-only; −25.5 GiB vs full 41.8 GiB masters), KV pool 18.21 GiB elastic to 33.26 GiB |
| Engine | Basalt fork — stock v0.11.0 / v0.12.0 release binaries cannot load the qad8 hot-grid pack path; use the fork build ([recipe repo](https://github.com/gsgun/muse-glimmer-1.5-qad8-bf16ste3-rtx-pro-6000)) |

## Reproduce

Per-variant manifests with pack SHA-256s:
[`reproduce/`](./tree/main/reproduce) in this repo, mirrored in the
[recipe repo `reproduce/`](https://github.com/gsgun/muse-glimmer-1.5-qad8-bf16ste3-rtx-pro-6000/tree/main/reproduce).

## Recipe / build notes

Full machine contract, fork build, bench protocol, and gates:
https://github.com/gsgun/muse-glimmer-1.5-qad8-bf16ste3-rtx-pro-6000

by GSGun — QAD8 re-encode of Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED (Apache-2.0) · Basalt fork
