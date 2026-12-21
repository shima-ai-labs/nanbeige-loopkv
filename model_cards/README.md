# Model cards

Model cards for the Nanbeige4.3-3B-SlidingKV variants:

- [`10G_loopshare_8KV.md`](10G_loopshare_8KV.md) — 8 KV heads, 10 unique global KV slots, 23 sliding slots (`W=2048`, `S=16`), 11 loop-KV shared readers; 5.68 GiB KV at 512K `q4_0`.
- [`10G_loopshare_4KV.md`](10G_loopshare_4KV.md) — 4 KV heads (activation-clustered GQA 8→4), same hybrid layout; 2.84 GiB KV at 512K `q4_0`.
- `10G_loopshare_2KV` — planned; no trained/evaluated checkpoint yet.

These are the initial local (RTX 5060 Ti 16 GB) self-distilled checkpoints. Larger-scale full-parameter runs on Lium cloud GPU compute, funded by a research grant from [Lium](https://lium.io), are planned; model cards will be updated with the resulting weights, GGUF exports, and evaluations.

All variants are Apache-2.0. See the repository [LICENSE](../LICENSE).
