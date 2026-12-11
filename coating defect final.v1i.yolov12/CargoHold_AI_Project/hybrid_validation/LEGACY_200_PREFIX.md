# Legacy 200-image Tier 1 report (2026-11-06)

> **Preserved summary.** The original generated JSON/Markdown were overwritten
> during the full-valid re-run on 2026-11-07. This file keeps the recorded key
> numbers so the biased run can still be compared. Do **not** use it as the
> current gate result.

- Tier 1 sample: first **200** valid images sorted by filename (biased prefix,
  no `wet_area_water`, only 9 `oil_marks` instances).
- Tier 1 macro-F1: **0.7322**
- Matched instances: **583**
- Family accuracy: 1.0000
- Cross-family rate: 0.0000
- Tier 2 (already full valid): mask mAP50-95 **0.2233**, mAP50 0.4481,
  mAP75 0.1857, box mAP50-95 0.2675.
- Gate: **FAIL**, 11 failures.
- Warning: `gate.tier1_family_not_in_valid` (moisture had no GT in the prefix).

| Family | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| contamination | 3 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| surface_degradation | 580 | 474 | 864 | 0.5503 | 0.4017 | 0.4644 |
| moisture | 0 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |

Corrected full-valid report:
`../hybrid_validation_full/hybrid_validation_report.md`
