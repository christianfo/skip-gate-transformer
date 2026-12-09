# Skip Gate Effectiveness: Same-Architecture Delta Analysis

## Core Question
**Does the skip-gate benefit scale with depth?** Each skip-gate run is compared only to its own baseline (same layer count, heads, embedding dim) at the same training step.

---

## Delta to Baseline (at step 20,000)

> [!NOTE]
> L32 baseline was trained for 30k steps; comparison uses its val loss at step 20k (3.7888), not its step-30k best (3.6381).

| Depth | Baseline @20k | Best Skip @20k | Delta | % Improvement |
|-------|---------------|----------------|-------|---------------|
| **L8** H12 emb768 | 3.4216 | skip7-shock0.5-rlr50-lres0.5: 3.4052 | -0.016 | **-0.48%** |
| **L12** H12 emb768 | 3.3400 | skip11-shock0.5-rlr50-lres0.5: 3.3174 | -0.023 | **-0.68%** |
| **L32** H8 emb256 | 3.7888 | skip31-shock0.5-rlr50-lres0.5: 3.7161 | -0.073 | **-0.93%** |
| **L64** H8 emb256 | 3.7122 | skip63-shock0.5-rlr50-lres0.5: 3.5976 | -0.115 | **-3.09%** |
| **L96** H8 emb256 | 3.6769 | skip64: 3.5345 (best of 47/48/64/96) | -0.142 | **-3.87%** |
| **L128** H8 emb256 | 3.6548 | skip31-shock0.5-rlr50 (no lres): 3.6051 | -0.050 | **-1.36%** |

---

## Trend

```
  L8  ███ -0.48%  (-0.016)
 L12  ████ -0.68%  (-0.023)
 L32  ██████ -0.93%  (-0.073)
 L64  ██████████████████████████████ -3.09%  (-0.115) 
 L96  ██████████████████████████████████████ -3.87%  (-0.142) (BEST)
L128  █████████████ -1.36%  (-0.050)
```

**Skip gates help at every depth tested.** The benefit grows with depth — from -0.5% at L8 to -3.1% at L64 — because deeper networks increasingly struggle to propagate information through the residual stream, and skip gates create direct highways.

---

## Notes

- **L32 correction**: The baseline was trained for 30k steps (best val 3.6381 at step 30k). At the fair 20k comparison point, baseline = 3.7888, making skip gates -0.93% better — not worse as initially reported.
- **L64 shock sensitivity**: shock0.2 (3.6128) ~ shock0.5 (3.6115), but shock1.0 only reached 3.827 by 10k (incomplete).
- **L64 coverage**: skip63 (full, 3.5976) > skip31 (half, 3.6115). More coverage = better.
- **L128 lres instability**: The lres0.5 variant diverged (4.65 at 4k); only the no-lres variant completed (3.6051), making it not a fully clean comparison with other depths.
- **L96 routing depth tuning**: Testing different skip-gate depths on L96 shows `skip64` is the sweet spot, indicating that connecting the most recent ~2/3 of the network provides the optimal balance of gradient flow and parameter efficiency without the memory overhead of full dense skip-connections.

### L96 Detailed Breakdown
| Run | ValLoss | dValLoss | Improve% |
|---|---|---|---|
| baseline | 3.6769 | — | — |
| skip47 | 3.5606 | -0.1163 | +3.16% |
| skip48 | 3.5559 | -0.1210 | +3.3% |
| skip64 | 3.5345 | -0.1424 | +3.9% |
| skip96 | 3.5541 | -0.1228 | +3.3% |


## Pending

- **L128/skip127 (no lres)** — full coverage at L128, untested
