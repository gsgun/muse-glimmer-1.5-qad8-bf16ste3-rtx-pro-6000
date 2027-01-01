# Reproduce — QAD8 packs (per-variant)

| variant | pack | manifest | SHA256SUMS |
|---|---|---|---|
| STE3 | `Muse-Glimmer-1.5-30B-DERISKED-QAD8-BF16STE3.basalt` | [`reproduce.json`](reproduce.json) | [`SHA256SUMS`](SHA256SUMS) |
| STE4-v2 (production) | `Muse-Glimmer-1.5-30B-DERISKED-QAD8-BF16STE4.basalt` | [`reproduce-ste4-v2.json`](reproduce-ste4-v2.json) | [`SHA256SUMS-ste4-v2`](SHA256SUMS-ste4-v2) |

Verify with `sha256sum -c SHA256SUMS` / `sha256sum -c SHA256SUMS-ste4-v2`
(run inside the directory holding the pack file).

Common pipeline: source checkpoint `Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED`
-> QAD8 dual-section converter (E4M3/BF16 masters retained + FP4 E2M1 block-scale
decode caches, bit-exact STE rounding) -> Basalt fork serve. STE4-v2 adds the
300-step STE LoRA-QAT merge and the static `input_scale` activation scales
(104 tensors) before packing; see each manifest for the exact engine commits
and serve flags.

S4/S5 raw artifacts for STE4 / STE4-v2 were session-generated on orion and
not archived; the README/hf_card tables are the record. STE3 gate raw JSON:
[`../MEASURED/qad8-rule1-ste3-v3.json`](../MEASURED/qad8-rule1-ste3-v3.json).
