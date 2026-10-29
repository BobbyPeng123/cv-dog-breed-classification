# Ten-Breed HOG and Pretrained-Feature Comparison

## Purpose and scope

This branch compares two classifiers on the same ten-breed Stanford Dogs split. The existing work supplied the breed selection, `data/splits.csv`, and initial HOG extraction implementation. This branch adds classifier training, held-out evaluation, full HOG error auditing, and a MobileNetV2 feature pipeline.

Both pipelines read the existing split manifest. Its SHA-256 is:

```text
3caa3a3bd1a2ef7463d2ae45e5401d1be1f30510b2060c9ed98fb18eeadbfd8a
```

The split contains 1,206 training, 259 validation, and 259 test images. Both methods evaluate the same 259 test image identities and labels.

## Work completed

### HOG baseline

The existing HOG extraction code resizes complete images to 128 x 128, converts them to grayscale, and extracts 1,764-dimensional descriptors using 9 orientations, 16 x 16-pixel cells, and 2 x 2-cell blocks.

This branch adds a `LinearSVC` training and evaluation pipeline. It selects `C` using validation macro-F1, with validation accuracy and then lower `C` as tie-breakers. The selected value is `C = 0.01`; the final classifier is fitted on training plus validation data and evaluated once on the test split.

The branch also adds a full-test audit. It measures all 259 test images and creates a local HTML gallery containing all 205 HOG misclassifications, grouped by actual and predicted breed.

### Pretrained-feature comparison

A separate pipeline uses frozen torchvision MobileNetV2 `IMAGENET1K_V2` weights. It applies the official weight preprocessing, extracts the 1,280-dimensional classifier input after global average pooling, and trains a `StandardScaler` plus `LinearSVC`. No MobileNetV2 weights are fine-tuned.

The same validation rule selects `C = 0.001`. The final downstream classifier is fitted on training plus validation data and evaluated on the exact same test samples as HOG.

## Results

| Method | Test accuracy | Test macro-F1 | Test top-3 accuracy |
| --- | ---: | ---: | ---: |
| HOG + LinearSVC | 0.2085 | 0.2078 | 0.4595 |
| MobileNetV2 embeddings + scaler + LinearSVC | **0.8842** | **0.8819** | **0.9846** |

MobileNetV2 features improve accuracy by 0.6757, macro-F1 by 0.6741, and top-3 accuracy by 0.5251 on this test split.

The HOG model most often confuses malamute with Siberian husky and Labrador retriever with golden retriever. With MobileNetV2 features, the largest remaining directed confusions are Cardigan to Pembroke (7 images) and malamute to Siberian husky (6 images). Visually similar breed groups therefore remain informative even after the large overall improvement.

## Detailed records

Start with these files:

- [`results/ten_breed_comparison.csv`](../results/ten_breed_comparison.csv): direct same-test-set metric comparison.
- [`results/hog_svm/run.md`](../results/hog_svm/run.md): complete HOG configuration, results, findings, and interpretation context.
- [`results/mobilenet_v2_svm/run.md`](../results/mobilenet_v2_svm/run.md): complete MobileNetV2 configuration, feature identity, findings, and interpretation context.

Supporting evidence:

- `results/<run>/metrics.json`: final metrics and class order.
- `results/<run>/validation.csv`: validation results for each `C` candidate.
- `results/<run>/confusion_matrix.csv`: raw test confusion matrix.
- `results/<run>/test_predictions.csv`: sample-level actual and predicted labels.
- [`results/hog_svm/error_analysis/all_test_images.csv`](../results/hog_svm/error_analysis/all_test_images.csv): predictions and image measurements for all HOG test samples.
- `src/analyze_hog_errors.py` generates a local summary and HTML gallery from the audit CSV and source images.
- [`results/mobilenet_v2_svm/feature_metadata.json`](../results/mobilenet_v2_svm/feature_metadata.json): pretrained weight identity, library versions, feature shapes, and cache hashes.

Implementation and configuration:

- [`src/hog.py`](../src/hog.py) and [`src/train_hog_svm.py`](../src/train_hog_svm.py): HOG extraction and classification.
- [`src/analyze_hog_errors.py`](../src/analyze_hog_errors.py): full HOG test-set audit.
- [`src/extract_pretrained_features.py`](../src/extract_pretrained_features.py): frozen MobileNetV2 feature extraction.
- [`src/train_pretrained_svm.py`](../src/train_pretrained_svm.py): pretrained-feature classifier and evaluation.
- [`configs/mobilenet_v2_features.json`](../configs/mobilenet_v2_features.json): frozen pretrained-feature experiment choices.

The `results/` directory stores reviewable evidence for this branch. Each method has a `run.md` record, final metrics, validation results, a confusion matrix, and sample-level predictions. Feature arrays, fitted models, raw images, and virtual environments remain in the local workspace.

## Reproduction

Place the extracted Stanford Dogs `Images` directory next to the repository at `../images/Images`. The reproduction commands below read the committed `data/splits.csv`. `src/prepare_data_small.py` serves experiments that establish a new split.

HOG baseline:

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python src/hog.py
./.venv/bin/python src/train_hog_svm.py
./.venv/bin/python src/analyze_hog_errors.py
```

Pretrained-feature comparison:

```bash
./.venv/bin/python -m pip install -r requirements-pretrained.txt
./.venv/bin/python src/extract_pretrained_features.py
./.venv/bin/python src/train_pretrained_svm.py
```

Git stores the implementation, configuration, metrics, predictions, confusion matrices, feature metadata, and run records. The local environment stores raw images, virtual environments, feature arrays, pretrained weights, and fitted model files.

## Relation to prior work

Borwarnginn et al. (2019) studied HOG and SVM with a different dataset, preprocessing pipeline, HOG configuration, and nonlinear SVM. The current HOG run implements the linear-SVM baseline specified in the team proposal.

## Technical references used by this branch

- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. IEEE/CVF Conference on Computer Vision and Pattern Recognition. https://doi.org/10.1109/CVPR.2018.00474
- Torchvision MobileNetV2 model and weight documentation: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v2.html
- Borwarnginn, P., Thongkanchorn, K., Kanchanapreechakorn, S., & Kusakunniran, W. (2019). *Breakthrough Conventional Based Approach for Dog Breed Classification Using CNN with Transfer Learning*. 2019 11th International Conference on Information Technology and Electrical Engineering.
