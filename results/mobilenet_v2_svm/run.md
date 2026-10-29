# 2026-10-28-mobilenet-v2-svm — Ten-breed pretrained-feature comparison

**Status: Completed**

- Contributor: Xiangyi Peng
- Execution date and time zone: 2026-10-28, America/Chicago
- Code revision: uncommitted working tree on `features/ten-breed-mobilenetv2`; record final commit SHA when committed
- Environment: Python 3.11; PyTorch 2.2.2; torchvision 0.17.2; NumPy 1.26.4; pandas 2.3.3; scikit-learn 1.9.1
- Hardware: Intel MacBook Pro; feature extraction used the MPS device
- Commands: `./.venv/bin/python src/extract_pretrained_features.py --batch-size 32`, then `./.venv/bin/python src/train_pretrained_svm.py`
- Dataset: same local Stanford Dogs images and fixed ten-breed manifest as the HOG baseline
- Split manifest: `data/splits.csv`, SHA-256 `3caa3a3bd1a2ef7463d2ae45e5401d1be1f30510b2060c9ed98fb18eeadbfd8a`
- Counts: 1,206 train; 259 validation; 259 test
- Feature extractor: torchvision MobileNetV2 with `MobileNet_V2_Weights.IMAGENET1K_V2`, frozen with no fine-tuning
- Preprocessing: official weight transform; RGB, resize shorter side to 232, center crop 224, ImageNet normalization
- Feature layer: 1,280-dimensional classifier input after global average pooling
- Classifier: training-fitted `StandardScaler` followed by `LinearSVC`
- C candidates: 0.001, 0.01, 0.1, 1, 10
- Selection: highest validation macro-F1, then validation accuracy, then lower C; selected `C = 0.001`
- Final fit: train plus validation (1,465 images)
- Evaluation: same held-out 259-image test split used by the HOG baseline; evaluated once after model selection

## Evidence

- Feature identity and hashes: `results/mobilenet_v2_svm/feature_metadata.json`
- Metrics: `results/mobilenet_v2_svm/metrics.json`
- Validation sweep: `results/mobilenet_v2_svm/validation.csv`
- Predictions: `results/mobilenet_v2_svm/test_predictions.csv`
- Confusion matrix: `results/mobilenet_v2_svm/confusion_matrix.csv`
- Git stores the feature metadata and small evaluation evidence. The local cache contains the model and feature arrays.

## Results

- Test accuracy: 0.884170 (229/259)
- Test macro-F1: 0.881935
- Test top-3 accuracy: 0.984556 (255/259)
- Compared with HOG on the same test samples: +0.675676 accuracy, +0.674099 macro-F1, and +0.525097 top-3 accuracy

## Findings and interpretation context

- German shepherd, beagle, and golden retriever each achieved 100% recall on this test split. Cardigan was lowest at 14/24 (58.3%).
- The largest remaining confusions were Cardigan to Pembroke (7) and malamute to Siberian husky (6). These pairs match the visually similar breed groups highlighted by the project.
- MobileNetV2 remained frozen. Project data fitted the downstream scaler and linear SVM.
