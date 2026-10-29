# Minimal additions to the current midterm report

Keep the current title, members, section order, and existing wording. The following two corrections and additions update the results without rewriting the report. The original Kaggle source statement refers to the team's initial experiment and is retained.

## Two small corrections to existing sentences

- Change “the same set of dogs from the Stanford Dogs dataset” to “the same set of dog images from the Stanford Dogs dataset”.
- Replace “We also used a random seed 100 to make sure every member of the group can work on the same split.” with “We also used a random seed of 100 and shared the saved split file so that every member of the group can work on the same split.”

## Under Four-Retriever Classification Experiment

This experiment uses 400 images from four retriever breeds: Flat-Coated Retriever, Curly-Coated Retriever, Golden Retriever, and Labrador Retriever. Each breed has 64 training, 16 validation, and 20 test images. On the 64 validation images, HOG achieved 32.81% accuracy and the original MobileNetV2 feature pipeline achieved 95.31%. These are validation results and should not be compared directly with the ten-breed test results.

## After the existing HOG paragraph

The second approach uses a pretrained MobileNetV2 model to extract 1280 features from each image. The MobileNetV2 weights are kept fixed, and the extracted features are standardized before training a linear SVM classifier. For both approaches, we selected the SVM parameter C using the validation set, then trained the final classifier on the training and validation images together. Both approaches were evaluated on the same 259 test images.

| Approach | Accuracy | Macro-F1 | Top-3 accuracy |
| --- | ---: | ---: | ---: |
| HOG + linear SVM | 20.85% | 0.2078 | 45.95% |
| MobileNetV2 features + linear SVM | 88.42% | 0.8819 | 98.46% |

MobileNetV2 features performed better than HOG features on this split. However, visually similar breeds still caused errors, including Cardigan and Pembroke, and Malamute and Siberian Husky.

![Ten-breed HOG and MobileNetV2 comparison](figures/ten_breed_hog_mobilenet_comparison.png)

*Figure 1. HOG and MobileNetV2 results on the same 259 test images. All scores use a 0–1 scale. A later audit of recovered images found one validation/test duplicate; results excluding this image are reported below.*

## Continue with the additional experiments

We also compared frozen features from pretrained ResNet18 and EfficientNet-B0 using the same preprocessing and classifier settings. A randomly initialized, frozen ResNet18 was included as a control, using three random seeds. The networks were not fine-tuned or trained from scratch. During the rerun, we found that one validation image and one test image had identical bytes in the recovered dataset. The following results exclude that test image and use the remaining 258 test images.

| Features + linear SVM | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| Pretrained MobileNetV2 | 88.37% | 0.8803 |
| Pretrained ResNet18 | 88.37% | 0.8788 |
| Pretrained EfficientNet-B0 | 92.64% | 0.9255 |
| Random frozen ResNet18, three-seed mean | 21.83% | 0.2076 |

EfficientNet-B0 achieved the highest validation accuracy among these three pretrained models, so it is a useful candidate for our next fine-tuning experiment. These experiments evaluate image-based classification and do not establish a dog's genetic ancestry or temperament. Possible overlap with ImageNet pretraining images has not been fully checked.

![Ten-breed frozen-backbone comparison](figures/ten_breed_backbone_ablation.png)

*Figure 2. Frozen-feature accuracy on 258 test images after excluding the recovered test image that duplicated a validation image. The random ResNet18 bar shows the mean and sample standard deviation across three initialization seeds, not a confidence interval.*

## Evidence for the additions (not part of the report text)

- [Original ten-breed HOG metrics](../results/hog_svm/metrics.json) and [MobileNetV2 metrics](../results/mobilenet_v2_svm/metrics.json).
- [Original four-retriever experiment](../experiments/four_retrievers/README.md). Its 95.31% MobileNet result uses the original ONNX pipeline; it is not the new Torchvision reference.
- [Backbone ablation summary](../results/backbone_ablation/summary.csv) and [duplicate audit](../results/backbone_ablation/duplicate_image_audit.json).
- [Complete ablation methods and limitations](backbone-ablation.md). The two study subsets share source images and are not independent external evaluations. Original ten-breed image hashes were not recorded; the exact-byte duplicate was verified in the recovered mirror inputs.
