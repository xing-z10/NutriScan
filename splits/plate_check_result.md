# Plate-grouping spot check

Sample: `splits/plate_check_sample.csv` (seed 0, grouping after `merge_repeat_scans`),
images viewed in `data/plate_check_sheet.png` (not committed).

| Check | Samples | Result |
|---|---|---|
| Same plate: all scans in a group show one dish being built up | 12 (S01-S12) | 12 / 12 correct |
| Boundary: close-in-time scans in different groups are different dishes | 6 (B01-B06) | 6 / 6 correct |

Notes:
- S01, S03-S07, S09-S11: same dishware, food added step by step.
- S02, S08, S12: the first scan is a single item on a small plate or bowl
  (melon, cantaloupe, apple); the next scan is a larger plate with that same item
  plus more food. The dishware changes but the food carries over, so grouping
  them together is correct and avoids leakage.
- B01-B06: clearly different dishes (different food and/or dishware).

Earlier fix found during this check: repeat scans of an unchanged plate
(e.g. dish_1556575273 ... dish_1556575558, all 151-152 g / 103.3 kcal) had been
split into separate groups; `merge_repeat_scans` now merges them.
