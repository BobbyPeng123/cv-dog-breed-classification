# Exploratory Export - 399-Sample Mixed-Breed Benchmark

**Status: Imported exploratory evidence; not reproduced by the repository runner**

- Evaluated sample count: 399
- Input annotation rows reported by the source export: 400
- Excluded sample count: 1
- Execution command: unavailable
- Code commit used for the original execution: unavailable
- Configuration: embedded in the original interactive workflow; exact effective configuration unavailable
- Environment and dependency versions: unavailable
- Hardware: GPU runtime; exact model unavailable
- Import date: 2026-11-30
- Scope: exploratory recovery of externally assigned source category labels

## Evidence

- `metrics.json` consolidates every exported aggregate table, source-file hashes, metric definitions, and validation notes.
- `predictions.csv` contains 4,788 ImageNet rows across six models and two vocabularies, plus 399 Qwen rows.
- Initial three-model metrics were recomputed from 1,197 exported sample-level predictions and matched the exported summary exactly.
- The ImageNet detail groups and Qwen log each contain 399 ordered samples. Sample identifiers were restored only after checking row-order equality against the initial prediction export.
- Reviewed figures are stored in `docs/figures/mixed_breed_benchmark/`.

## Limitations

The external labels are source category labels, not DNA- or pedigree-verified ancestry. Most VLM, fusion, TTA, grouping, and fine-tuning exports retained aggregate values only, so their metrics cannot be independently recomputed per sample. The 24-class ImageNet detail export does not retain the third predicted label or the one-label Top-3 flag. Exact execution revisions, package versions, hardware details, and commands were not retained.

These files preserve prior exploratory evidence. They do not establish that the repository runner reproduces the same values. A future reproduction must use the fixed source data and save a new full-run directory rather than overwrite this import.
