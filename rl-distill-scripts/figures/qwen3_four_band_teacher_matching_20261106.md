# Four-band distillation: teacher matching

Updated 2026-11-06T12:56:57.478967+00:00.

Verified student-versus-teacher comparisons: 20/20. Each uses 300 questions ×32 responses.

Gaps are student minus teacher, in percentage points. Brackets show paired question-bootstrap 95% intervals.

| Student checkpoint | Difficulty | Pass@1 gap [95% interval] | Pass@32 gap [95% interval] |
|---|---|---:|---:|
| student-base | easy | +13.24 [+11.43, +15.07] | +6.00 [+3.33, +9.00] |
| student-step250 | easy | -3.23 [-4.48, -1.98] | -1.00 [-4.00, +1.67] |
| student-step500 | easy | -2.74 [-3.97, -1.52] | -0.67 [-3.33, +2.00] |
| student-step750 | easy | -3.72 [-4.90, -2.54] | -1.00 [-4.00, +1.67] |
| student-step1000 | easy | -2.99 [-4.21, -1.79] | -0.33 [-3.67, +3.00] |
| student-base | medium | +11.03 [+9.77, +12.31] | +25.33 [+20.00, +30.67] |
| student-step250 | medium | -1.76 [-2.51, -1.02] | -5.67 [-11.33, +0.00] |
| student-step500 | medium | -0.98 [-1.75, -0.21] | -3.00 [-8.67, +2.67] |
| student-step750 | medium | -0.99 [-1.75, -0.23] | -1.00 [-6.67, +4.67] |
| student-step1000 | medium | -1.10 [-1.85, -0.34] | -3.67 [-8.67, +1.33] |
| student-base | hard | +4.57 [+3.68, +5.48] | +27.33 [+21.33, +33.33] |
| student-step250 | hard | -0.58 [-1.19, +0.01] | -2.33 [-8.00, +3.33] |
| student-step500 | hard | -0.36 [-0.90, +0.14] | -0.67 [-6.67, +5.33] |
| student-step750 | hard | -0.32 [-0.92, +0.26] | -3.33 [-9.33, +2.67] |
| student-step1000 | hard | +0.04 [-0.52, +0.60] | -3.00 [-8.33, +2.67] |
| student-base | very_hard | +1.68 [+0.98, +2.38] | +15.00 [+9.00, +21.00] |
| student-step250 | very_hard | -0.23 [-0.58, +0.10] | -0.33 [-5.00, +4.33] |
| student-step500 | very_hard | +0.07 [-0.32, +0.45] | +1.33 [-4.33, +7.00] |
| student-step750 | very_hard | -0.25 [-0.69, +0.11] | -3.67 [-8.33, +1.00] |
| student-step1000 | very_hard | -0.40 [-0.81, -0.03] | -4.33 [-9.33, +0.67] |

Descriptive 95% percentile intervals for student-minus-teacher gaps in percentage points. Intervals resample questions, are not adjusted for multiple comparisons, and do not measure variation across training seeds. An interval containing zero is not proof of equivalence. These are validation results, not an independent test set.

All accuracy and KL groups are verified. Assess these accuracy gaps alongside the per-band KL results in qwen3_four_band_base_distill_20261106.md.
