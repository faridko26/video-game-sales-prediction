# Cleaning log

1. Read the raw VGChartz CSV without editing it in place.
2. Converted sales strings with `k`, `m`, or `b` suffixes into millions.
3. Removed records without usable `Total Sales`; missing sales were not treated as zero.
4. Removed duplicate `game_url` values.
5. Removed aggregate console rows labeled `All` or `Series`.
6. Parsed release dates and kept records with valid release years in the project range.
7. Filled missing categorical feature values with `Unknown`.
8. Created `hit = 1` when total sales were at least 1.0 million units.
9. One-hot encoded categorical fields inside the modeling pipeline. The encoder is fitted on training data only and ignores unseen categories.
10. Sorted modeling records by release year and game name before splitting. This creates a time-ordered evaluation in which newer releases are tested separately.

The final processed file contains 18,825 records and 23 columns. It contains 17,327 below-threshold records and 1,498 hit records.
