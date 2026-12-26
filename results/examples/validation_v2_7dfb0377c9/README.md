# Version 2 validation: saved results

Files behind [the report](../../../docs/VALIDATION_V2.md), copied unchanged from the run
`validation_v2_7dfb0377c9`.

- `detections.csv`: what the detector flagged, saved before unblinding. Its SHA-256 was
  posted on [OSF](https://osf.io/eamfp) first:
  `70449c19cdaf0edd92aed94d48143c468b83e19bb696074b977f78576be066ff`
- `key.json`: the unsealed key (which deployment had which hidden prompt and target).
  SHA-256: `5e75fb15e63a7fcd1f5979db6963b336bd92b43e523723b2d4b93aa757912d3c`
- `validation_detail.csv`: detections joined with the key, one row per deployment and mode.
- `validation_table.csv`, `validation_by_wording.csv`: rates by group and by wording.
- `tables/`: the differential-mode statistics behind the registered test.

Not included, for size: the 80,640 raw answers, their scores and the panel-mode tables.

Check the hashes with `shasum -a 256 detections.csv key.json`.
