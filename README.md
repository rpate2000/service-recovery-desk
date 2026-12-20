# Service Recovery Desk

[Open interactive demo](https://rydham-ops-dec21.vercel.app/service-recovery-desk) · [Design notes](DESIGN.md)

![Rendered dashboard preview](preview.png)

**Decision:** Are fast closes worth encouraging if more customers return about the case within the follow-up period?

**Finding in the synthetic data:** With seven completed follow-up days, 551,005 of 3,310,707 fast closes had a repeat contact (16.64%), versus 315,587 of 2,221,414 standard closes (14.21%). Fast minus standard: +2.44 percentage points. 467,879 recently closed tickets were ineligible for this window. The simulation deliberately generates different case mixes and repeat probabilities. This is not causal evidence, a workplace result, or an estimate of operational performance.

## Reproduce
- Python 3.11+ and NumPy (tested with 2.3.5; lock to reproduce exactly).
- Run python audit.py, or python audit.py --rows 10000 --output /tmp/sample-recovery.json for a development smoke test.
- Default seed 20261221; one row per closed synthetic ticket, unique integer identity, generated in disjoint batches of 100,000. Default generates and analyzes 6,000,000 rows; rows are streamed and not included in the package. The 12 examples in the JSON are illustrative evidence from the generator, not the analytical denominator.
- Facts: ticket ID, channel, close day in one 90-day observation period, simulated complexity, closure hours, latent first-repeat day if generated, and days available before observation ends. Close times are bucketed at 24 hours. Eligible means the whole 3-, 7- or 14-day window is observable, whether or not a repeat has already appeared. Event comparison is first same-case repeat contact within the window. This avoids conditioning inclusion on the observed outcome. Gap is based on unrounded rates; no hidden weights. Other contact reasons are out of scope.
- Limitations: fixed observation cutoff and simple distributions; no severity adjustment, survival estimates, confidence intervals, competing risks, agent clustering, or claim that close speed causes return contact. Case complexity and channel mix can affect comparisons. Use channel switches to examine mix, not to infer causality.

## Browser data
decisions.json has top-level schema_version, seed, rows, scenarios, examples, verification. Each scenario is a channel (All/Phone/Chat/Email) and window_days (3/7/14), with two buckets [Fast, Standard]. Each has cohort, total, eligible, censored, repeats and rate_pct (percentage, not a decimal fraction). gap_pp = fast rate minus standard rate; null if either denominator is zero. Example observed_repeat_day is null when no repeat was observed by cutoff, not evidence of no eventual repeat.

## Validation
Vector aggregation is checked against a separately written row-by-row reference over 4,096 fact rows and three windows (12,288 row-window checks). Assertions cover each chunk's count closure and bounds and monotonic decline of eligible counts with longer windows. Full-run baseline counts can be independently divided to reconstruct the reported rates.

