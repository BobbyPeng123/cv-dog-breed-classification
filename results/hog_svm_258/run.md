# HOG baseline on the common 258-image test cohort

This is a completed fresh HOG feature extraction and linear-SVM rerun. It uses
the original feature and classifier functions in `src/hog.py` and
`src/train_hog_svm.py`, with the existing train/validation identities unchanged.
The test identity whose recovered bytes also appear in validation is excluded.
The evaluated paths and labels exactly match the MobileNetV2, ResNet18, and
EfficientNet-B0 `test_without_fit_duplicates` results.

| Quantity | Result |
| --- | ---: |
| Training images | 1,206 |
| Validation images | 259 |
| Evaluated test images | 258 |
| Selected SVM C | 0.01 |
| Accuracy | 53/258 = 20.54% |
| Macro-F1 | 0.2047 |
| Top-3 accuracy | 118/258 = 45.74% |

HOG settings: resize to 128 × 128 before grayscale conversion; 9 orientations,
16 × 16-pixel cells, 2 × 2 cells per block, default L2-Hys normalization,
1,764 features. The SVM has no feature scaler. Validation macro-F1 selects C
from 0.001, 0.01, 0.1, 1, and 10, with accuracy and lower C as tie-breakers.
The final classifier is fitted on training plus validation.

All 258 top-1 predictions match the corresponding archived HOG predictions.
Top-3 is newly calculated from the rerun scores because the historical
prediction CSV did not preserve class rankings. This result therefore does not
relabel or reuse an aggregate metric from a different sample count.

`metadata.json` records hashes, source identities, excluded inputs, environment,
and timing. `input_hashes.csv`, `test_predictions.csv`, and `confusion_matrix.csv`
provide sample-level evidence. The predictions contain all class scores and
top-3 labels. Independent recomputation verified accuracy, macro-F1, top-3,
confusion matrices, and exact agreement of sample identities with the backbone
comparison. No warnings were recorded.

The recovered inputs came from pinned mirrors; historical image byte identity
cannot be proved without the original hashes. The evaluation excludes the known
exact-byte fit/test overlap, not all possible near-duplicates or pretraining
overlap. Original HOG results and the saved split manifest were left unchanged.

To repeat into fresh output/cache locations:

```bash
.venv/bin/python src/evaluate_hog_258.py --threads 4 \
  --output outputs/hog_258_reproduction \
  --cache data/features/hog_258_reproduction
```
