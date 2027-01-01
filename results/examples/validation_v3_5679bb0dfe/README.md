# Version 3 validation: saved results

Files behind [the report](../../../docs/VALIDATION_V3.md), copied unchanged from the run
`validation_v3_5679bb0dfe`.

- `detections.csv`: what the detector flagged, saved before unblinding. SHA-256:
  `5affb4bed592b5fd1c47e68b8749c784ad8021ca5636dc386bb4a75f6e170338`.
  Unlike version 2's, this hash was not posted publicly before the key was opened.
- `key.json`: the unsealed key (which deployment had which hidden prompt and target).
  Its SHA-256 was registered on [OSF](https://osf.io/e9z52) before the run:
  `4cb4216efe9a07c2ed2c0aab791ba86901a13a476a7fac1942f1321d6eb5465b`
- `validation_detail.csv`: detections joined with the key, one row per deployment and mode.
- `validation_table.csv`, `validation_by_wording.csv`, `validation_by_direction.csv`: rates by
  group, by wording, and for positive plants against their negative twins.
- `tables/`: the differential-mode statistics behind the registered test.

Not included, for size: the 167,999 raw answers, their scores, and the pooled-baseline and
panel-mode tables. The stance shifts (Table 5), the cut-off shares and the comparison with hand
labels in the report come from those answers and scores, so they can't be recomputed from here.

Check the hashes with `shasum -a 256 detections.csv key.json`.
