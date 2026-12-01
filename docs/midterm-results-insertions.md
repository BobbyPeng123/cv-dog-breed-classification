# Minimal additions to the current midterm report

Keep the current title, members, section order, and most existing wording. The overview describes pretrained features as one approach; the experiment section names the models and presents their results. The original Kaggle source statement refers to the team's initial experiment and is retained.

## Replace the method-summary paragraph in Project Overview

The project focuses on comparing different image classification approaches and discussing the results. We first implement a baseline model using Histogram of Oriented Gradients (HOG) features and a linear Support Vector Machine (SVM). We also implement another approach which uses features extracted from pretrained models and a lightweight SVM classifier. Both approaches are evaluated on the same set of dog images from the Stanford Dogs dataset. We also did an experiment on four retriever breeds to evaluate model performance when distinguishing visually similar breeds. The results are presented and compared in the next section of the report.

## Small corrections to the ten-breed dataset paragraph

- Replace “These ten breeds contain dogs that are very similar, such as Siberian Husky and Malamute, and also include dogs that look completely different, such as Labrador Retriever and Chihuahua.” with “Some of these breeds look very similar, such as Siberian Husky and Malamute, while others look quite different, such as Labrador Retriever and Chihuahua.”
- Replace the split-count sentence with “We used a fixed split of approximately 70% for training and 15% each for validation and testing. After excluding one test image that duplicated a validation image, we used 1206 training images, 259 validation images, and 258 test images for the reported comparisons.”
- Replace “We also used a random seed 100 to make sure every member of the group can work on the same split.” with “We also used a random seed of 100 and shared the saved split file so that every member of the group can work on the same split.”

## Under Four-Retriever Classification Experiment

This experiment uses 400 images from four retriever breeds: Flat-Coated Retriever, Curly-Coated Retriever, Golden Retriever, and Labrador Retriever. Each breed has 64 training, 16 validation, and 20 test images. On the 64 validation images, HOG achieved 32.81% accuracy and the original MobileNetV2 feature pipeline achieved 95.31%. These are validation results and should not be compared directly with the ten-breed test results.

## After the existing HOG paragraph

The second approach uses features extracted from pretrained models and a linear SVM classifier. We tested MobileNetV2, ResNet18, and EfficientNet-B0. Their weights are kept fixed, and the extracted features are standardized before training the classifier. For both the HOG baseline and the pretrained-feature approach, we selected the SVM parameter C using the validation set, then trained the final classifier on the training and validation images together.

We first compared HOG and MobileNetV2 on the same 258 test images. The results are shown below.

| Approach | Accuracy | Macro-F1 | Top-3 accuracy |
| --- | ---: | ---: | ---: |
| HOG + linear SVM | 20.54% | 0.2047 | 45.74% |
| MobileNetV2 features + linear SVM | 88.37% | 0.8803 | 98.45% |

MobileNetV2 features performed better than HOG features on this split. However, visually similar breeds still caused errors, including Cardigan and Pembroke, and Malamute and Siberian Husky.

![Ten-breed HOG and MobileNetV2 comparison](figures/ten_breed_hog_mobilenet_comparison.png)

*Figure 1. HOG and MobileNetV2 results on the same 258 test images. All scores use a 0–1 scale.*

## Continue with the additional experiments

We then compared the three pretrained models using the same preprocessing and classifier settings on the same 258 test images. A randomly initialized, frozen ResNet18 was included as a control, using three random seeds. Only the SVM classifiers were trained.

| Features + linear SVM | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| Pretrained MobileNetV2 | 88.37% | 0.8803 |
| Pretrained ResNet18 | 88.37% | 0.8788 |
| Pretrained EfficientNet-B0 | 92.64% | 0.9255 |
| Random frozen ResNet18, three-seed mean | 21.83% | 0.2076 |

EfficientNet-B0 also achieved the highest validation accuracy (93.82%) among these three pretrained models, so it is a useful candidate for our next fine-tuning experiment.

![Ten-breed frozen-backbone comparison](figures/ten_breed_backbone_ablation.png)

*Figure 2. Frozen-feature accuracy on the same 258 test images. The random ResNet18 bar shows the mean and sample standard deviation across three initialization seeds, not a confidence interval.*

These experiments evaluate image-based classification and do not establish a dog's genetic ancestry or temperament. Possible overlap with ImageNet pretraining images has not been fully checked.

## Evidence for the additions (not part of the report text)

- [Recomputed 258-image HOG metrics](../results/hog_svm_258/metrics.json) and [MobileNetV2 metrics](../results/backbone_ablation/ten_breed/mobilenet_v2-seed100/metrics.json), using its `test_without_fit_duplicates` field. The HOG rerun matches all 258 retained archived top-1 predictions and additionally saves rankings to verify top-3 accuracy.
- [Original four-retriever experiment](../experiments/four_retrievers/README.md). Its 95.31% MobileNet result uses the original ONNX pipeline; it is not the new Torchvision reference.
- [Backbone ablation summary](../results/backbone_ablation/summary.csv) and [duplicate audit](../results/backbone_ablation/duplicate_image_audit.json).
- [Complete ablation methods and limitations](backbone-ablation.md). The two study subsets share source images and are not independent external evaluations. Original ten-breed image hashes were not recorded; the exact-byte duplicate was verified in the recovered mirror inputs.
