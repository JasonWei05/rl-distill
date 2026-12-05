# Historical Qwen3-1.7B very-hard evaluation audit

This audit concerns the old resample-filtered very-hard dataset at revision
`9bec69ca0c432e6286cafdf8b26b4c6aa737084e`, not the replacement all-zero8 split
published on 2026-11-04. The checkpoint is the seed-42 very-hard RL best at
step 810, with its eight-set math suite evaluated on October 19.

The observed reversal, 12.1042% on very hard versus 10.4375% on hard, is small
relative to variation across questions. It does not establish reward hacking
or heavy overfitting. The evidence supports noisy teacher-defined bands and
possible specialization; checkpoint selection on the same very-hard validation
set also favors that set. The grader and source labels have specific weaknesses,
so matching a saved grade does not establish sound reasoning.

## Reproducibility and uncertainty

| Check | Hard | Historical very hard |
|---|---:|---:|
| Questions | 300 | 300 |
| Responses | 4,800 | 4,800 |
| Correct responses | 501 | 581 |
| Mean accuracy | 10.4375% | 12.1042% |
| Questions with at least one success | 120 | 128 |
| Empirical pass@16 | 40.0000% | 42.6667% |
| Empty/truncated responses | 0 / 0 | 0 / 0 |
| Regrading disagreements | 0 | 0 |

All saved questions and gold answers match their pinned source splits; per-row
UIDs align with grades and the summaries recompute exactly. Both evaluation logs
use the same model cache, seed, vLLM version and inference settings. Regrading all
9,600 saved responses with the current strict last-box verifier completed with
zero errors and zero disagreements. The relevant grader files are unchanged
from the historical code checked during the investigation.

A 30,000-replicate bootstrap that resamples whole questions gives a
very-hard-minus-hard difference of +1.6667 percentage points with a 95% interval
of [-1.7083, +5.0417]. The sixteen responses to each question are kept together;
treating all 4,800 responses as independent would overstate precision.

| Model evaluated in the same suite | Hard | Historical very hard |
|---|---:|---:|
| 1.7B base | 3.8125% | 3.2917% |
| 1.7B medium-trained RL best | 14.6250% | 12.0833% |
| 1.7B hard-trained RL best | 12.1250% | 11.2500% |
| 1.7B very-hard-trained RL best | 10.4375% | 12.1042% |

The last row's reversal is compatible with specialization, but these comparisons
alone cannot measure memorization or separate specialization from validation
selection effects. Historical progress notes report a widening training versus
validation gap late in the 1.7B run; a matched train/held-out trace audit would
be needed to quantify that separately.

## Trace findings and limits

Manual review was targeted, not a random sample of all traces. Some credited
answers have valid derivations, including very-hard vector projection and
trigonometric shift questions. Some have incorrect or unsupported reasoning
followed by the gold answer, in both bands. For example, very-hard UIDs
`deepscaler-4784` and `deepscaler-26117`, and hard UID `deepscaler-13765`, were
credited on the final value despite flawed derivations. Answer-only reward
does not certify the reasoning leading to that value.

The review of 49 hard and 75 very-hard credited non-exact final-box matches
mostly found equivalent fractions, radicals, formatting and omitted contextual
units. Two specific cases deserve separate treatment:

- Hard UID `deepscaler-7577`, response 9: the gold ratio is `3 : 2 : 1`, but
  the final box is `3/2`. The parser interprets the gold as `(3/2)/1`, so it
  falsely treats the final box as an equivalent complete answer. A minimal
  reproducer confirms this. The trace itself correctly derives both relative
  volumes in its body; this is a final-box grading weakness, not evidence that
  the model learned an intentional exploit. One credited response is affected
  in the reviewed non-exact matches (0.0208 percentage points of hard accuracy).
- Very-hard UID `deepscaler-24274`, response 1: the question asks for water
  volume percentage and exposed surface-area percentage, while the source gold
  contains only the latter, `55.5556%`. The credited trace gets the volume wrong
  and the area right. The source label and last-box contract cannot verify both
  requested parts. Other credited responses on this question were not all
  independently checked for their volume derivation.

Neither finding explains a broad very-hard performance advantage. The audit
does not claim that every exact-gold response has correct reasoning or that
all possible grading weaknesses have been excluded. Historical scores and
active training reward code were not silently changed during this audit.

There is one whitespace-normalized train/validation duplicate in the historical
very-hard split: validation UID `deepscaler-26725` and training UID
`deepscaler-4703`, a tangential-quadrilateral ratio question. It scores only
1/16. Removing that validation question increases mean accuracy slightly, from
12.1042% to 12.1237%, so this duplicate does not explain the reversal. No UID
overlap was found; the normalization check does not exclude more distant
semantic duplicates.

## Evidence

Downloaded artifacts, scripts and results are in
`.scale_train_supervisors/audits/q1p7b-vhard-best-20261104/`:
`structural-audit.json`, `regrade-summary.json`, `regrade-responses.jsonl`,
`overlap-details.json`, and `ratio-grader-reproducer.json`. The original saved
samples, grade flags, source datasets and comparison summaries are retained
there. The original S3 evaluation prefix is
`s3://scale-ml/genai/rl-distill/qwen3-math-suite-v1/q1p7b-rl-very_hard-best/`.

The dataset construction and new runs are documented separately in
[QWEN3_VERY_HARD_ZERO8_20261104.md](QWEN3_VERY_HARD_ZERO8_20261104.md).
