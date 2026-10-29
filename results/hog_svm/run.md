# 2026-10-28-hog-linear-svm — Ten-breed HOG baseline

**Status: Completed**

- Contributor: Xiangyi Peng
- Execution date and time zone: 2026-10-28, America/Chicago
- Code revision: uncommitted working tree based on `097bfa7`; record the final commit SHA when committed
- Environment: Python 3.11; NumPy 2.4.6; pandas 2.3.3; scikit-learn 1.9.1
- Hardware: MacBook Pro; detailed CPU/RAM not recorded
- Exact command: `./.venv/bin/python src/train_hog_svm.py`
- Dataset source and version: Stanford Dogs images; download archive checksum was not recorded
- Split manifest: `data/splits.csv`, SHA-256 `3caa3a3bd1a2ef7463d2ae45e5401d1be1f30510b2060c9ed98fb18eeadbfd8a`
- Counts: 1,206 train; 259 validation; 259 test
- Seed: 100
- Preprocessing: resize complete image to 128 x 128; convert RGB/RGBA to grayscale; no crop, histogram equalization, or augmentation
- HOG: 9 orientations, 16 x 16 pixels per cell, 2 x 2 cells per block; scikit-image default L2-Hys block normalization
- Classifier: `LinearSVC`; candidates `C = 0.001, 0.01, 0.1, 1, 10`
- Selection: highest validation macro-F1, then validation accuracy, then lower C; selected `C = 0.01`
- Final fit: train plus validation (1,465 images)
- Evaluation: held-out test split, 259 images; evaluated once after model selection
- Class order: Cardigan, Chihuahua, German_shepherd, Labrador_retriever, Pembroke, Siberian_husky, beagle, golden_retriever, malamute, pug

## Evidence

- Metrics: `results/hog_svm/metrics.json`
- Validation sweep: `results/hog_svm/validation.csv`
- Predictions: `results/hog_svm/test_predictions.csv`
- Confusion matrix: `results/hog_svm/confusion_matrix.csv`
- Full-test image audit: `results/hog_svm/error_analysis/all_test_images.csv`
- Local generated views: `src/analyze_hog_errors.py` writes a summary JSON and an HTML gallery of all 205 errors; both remain in the local workspace
- Model: local `results/hog_svm/model.joblib` (ignored by Git)
- HOG cache: local `data/features/` (ignored by Git)

## Results

- Test accuracy: 0.208494 (54/259)
- Test macro-F1: 0.207836
- Test top-3 accuracy: 0.459459 (119/259)

## Findings and interpretation context

- The ten-class uniform-chance reference is 0.10 for top-1 and 0.30 for top-3. The reported values are descriptive; statistical significance remains unevaluated.
- The largest directed confusions were malamute to Siberian husky (7) and Siberian husky to malamute (6). Labrador retriever and golden retriever were confused in both directions (5 each).
- Per-class recall was highest for pug (11/30) and lowest for Pembroke (2/27) and malamute (2/27).
- Mean brightness was 0.449 for correct images and 0.456 for errors; mean contrast was 0.232 versus 0.222, and mean saturation was 0.300 versus 0.298. The aggregate measurements show little separation between correct and incorrect predictions.
- This run represents complete images with grayscale shape features. The saved error gallery supports follow-up review of background, pose, scale, illumination, and color in individual predictions.
- The split manifest and its hash identify the evaluated samples. The downloaded Stanford Dogs archive checksum remains unrecorded, leaving the source archive identity unresolved.
- Borwarnginn et al. (2019) provides related HOG/SVM evidence using a different dataset, preprocessing pipeline, HOG configuration, and nonlinear SVM. This run evaluates the project-specific linear-SVM baseline defined in the proposal.
- The four-retriever experiment records results for a separate manifest and evaluation protocol. Its run record provides the context for those scores.
