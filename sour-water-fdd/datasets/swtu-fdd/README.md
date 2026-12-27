# SWTU fault diagnosis research dataset

Source: https://github.com/nogueira-ju/SWTU_FDD. The exact source revision is in `SOURCE_COMMIT`. The upstream license is CC0-1.0. The author generated these data in Aspen Plus Dynamics for a simulated two-column sour-water treatment unit.

Keep the published split. The verified training file contains 37,519 rows and the test file contains 22,525. Each row has 26 standardized feature values and one `CLASS` value. The 26 values represent 13 process variables at two adjacent sampling steps. Class 0 is normal operation and classes 1 through 6 are faults. See `manifest.json` for class counts.

Use these files to evaluate a separate row-level fault classifier. The exported files have no timestamps, run identifiers, engineering-unit values, or operating-mode labels. Historian trends, plant operating KPIs, and event-level timing need a different input. The live replay continues to use its timestamped synthetic dataset.

`sample-upload.csv` is an unlabeled 14-row example drawn from the published training split, with two examples from each class. It is for upload and interface checks. It has the exact 26 source feature columns and can be used once the classifier endpoint is available.
