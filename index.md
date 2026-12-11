# A Dog Breed Recognition System
**CS 566 Final Project**

Xuechen Jin, Zhibin Shen, Zhuoran Peng, Xiangyi Peng

## Contents
- [Problem Statement](#problem-statement)
- [Motivation](#motivation)
- [Datasets](#datasets)
- [Approach](#approach)
- [Implementation](#implementation)
- [Results](#results)
- [Problems Encountered](#problems-encountered)
- [Lessons Learned and Future Work](#lessons-learned-and-future-work)
- [Project Resources](#project-resources)

## Problem Statement
The goal of this project is to build a dog breed recognition system. Given a photo of a dog, the system estimates the most likely breed or combination of breeds based on its appearance. The system is designed to help animal shelters better understand a dog's possible breed, so they can provide adopters with more accurate expectations and adoption recommendations.

There are three main challenges in building this system:
1. Some dog breeds have very similar physical characteristics. For example, Siberian Huskies and Alaskan Malamutes can be difficult to tell apart.
2. Even dogs of the same breed can look quite different depending on their pose, lighting, and background.
3. For mixed-breed dogs, one breed's characteristics can be much more noticeable than the others, making the less dominant breed harder to identify.

## Motivation
We conducted this research to help address differences between the appearance of mixed-breed dogs in shelters and adopters' expectations. As a result, some dogs may be returned when adopters realize that their behavior and needs do not match those expectations. For example, a dog that resembles a Labrador may have Husky ancestry. Appearance and estimated breed alone do not establish the dog's temperament or activity needs.

By making more informative predictions for mixed-breed dogs, we hope our system can help shelters set realistic expectations, provide better care recommendations, and reduce the chance that dogs are returned.

## Datasets
Our dataset is divided into two categories: purebred dogs and mixed-breed dogs.

**Purebred dogs**: Training draws on the public Stanford Dogs dataset. Each image has only one breed label. The purebred baseline comparison includes 1,206 training images, 259 validation images, and 258 test images. VLM adapter training involves approximately 1,900 images.

**Mixed-Breed dogs**: The external mixed-breed evaluation includes 399 images across 20 crossbreed types and 24 parent-breed labels. Each image has two assigned breed labels.

## Approach
To recognize breeds from a single photo, especially for mixed-breed dogs, we explore both training-free vision-language methods and two-stage multimodal retrieval with reranking. Standard single-label classifiers assign probability to one class, so a dominant parent can obscure traits of the secondary parent in a mixed-breed image.

Our training-free approach employs SigLIP for independent breed scoring instead of mutually exclusive Softmax probabilities. Feature residual subtraction reduces the dominant Top-1 direction and helps expose secondary-parent traits. We also test a two-stage pipeline in which a fine-tuned SigLIP2 model proposes likely breed pairs and a frozen Qwen3-VL model reviews the candidates alongside their combined scores. Finally, we map fine-grained breed predictions into six AKC functional groups to provide broader category estimates for shelters.

## Implementation
- **Purebred and baseline models:** We train purebred classification baselines on a 1,206-image training split, with 259 validation and 258 test images. An additional experiment involves 4,250 purebred images for 24-breed CNN fine-tuning and approximately 1,900 Stanford Dogs images for VLM adapter tuning.
- **Evaluation protocol:** We evaluate on 399 valid mixed-breed photos spanning 20 crossbreed types and 24 parent breeds. Both@K measures whether both parent breeds appear in the Top-K predictions, while One@K measures whether at least one parent appears.
- **Training-free residual decoupling:** We integrate SigLIP-SO400M-384 prompt ensembling and horizontal-flip test-time augmentation with CLIP ViT-L/14 feature fusion. We subtract the Top-1 breed direction from the image embedding and rerank the remaining candidates.
- **Two-stage VLM pipeline:** A fine-tuned SigLIP2 adapter ranks candidate pairs across the 24 parent breeds. We shortlist the top six pairs for each image, ask frozen Qwen3-VL to review them, and integrate the two models' scores.
- **Shelter-oriented grouping:** We map the 24 parent breeds into six AKC functional categories and measure matching rates for both labels and at least one label at Top-2 and Top-3.

## Results
- **Baselines and control experiments:** On the 399 mixed-breed images, single-label CNN baselines reach at most 26.07% Both@2. Direct Qwen-VL prompting reaches 14.79% Both@2, while pixel-level Mixup fine-tuning reaches 23.31% Both@2.
- **Training-free residual decoupling:** Independent scoring with residual subtraction and feature fusion raises the Top-3 matching rate for both labels from 38.10% to 57.39%.
- **Two-stage SigLIP2 and Qwen3-VL:** The fine-tuned SigLIP2 pipeline with Qwen3-VL review reaches 50.38% Both@2, 91.23% One@2, and 66.67% Both@3 on the 399 mixed-breed images, compared with 46.87% Both@2 for the frozen baseline.
- **AKC functional groups:** Mapping predictions into six AKC groups reaches 76.94% Both@3 and 99.75% One@3. These broader categories may inform shelter discussions but do not establish individual care needs.

### Ten-breed classification

The classical baseline consists of Histogram of Oriented Gradients (HOG) features and a linear Support Vector Machine (SVM). The pretrained neural networks remain frozen, with a distinct linear SVM fitted for each feature set.

| Method | Test accuracy | Macro-F1 |
| --- | ---: | ---: |
| HOG + SVM | 20.54% | 0.2047 |
| Random ResNet18 + SVM, three-seed mean | 21.83% | 0.2076 |
| MobileNetV2 + SVM | 88.37% | 0.8803 |
| ResNet18 + SVM | 88.37% | 0.8788 |
| EfficientNet-B0 + SVM | 92.64% | 0.9255 |

All methods are compared on 258 test photographs. One test photograph whose bytes match a validation photograph in the repeat experiment is excluded.

EfficientNet-B0 achieves the highest accuracy in this comparison. The randomly initialized ResNet18 comparison also illustrates the importance of pretraining.

[View the backbone comparison figure](docs/figures/ten_breed_backbone_ablation.png).

### Mixed-breed pilot

A preliminary experiment evaluates 60 external photographs whose two assigned breed labels both belong to the ten-breed classification vocabulary.

| Model | Both@2 | Both@3 |
| --- | ---: | ---: |
| MobileNetV2 | 45.0% | 56.7% |
| ResNet18 | 56.7% | 73.3% |
| EfficientNet-B0 | 41.7% | 65.0% |

ResNet18 achieves the highest matching rates for both labels in this pilot. This differs from the single-breed classification ranking.

The pilot and the 399-image evaluation involve different candidate vocabularies and evaluation conditions.

## Problems Encountered
- **Dominant-parent suppression:** Prominent traits from one parent, such as coat texture or color, often suppress evidence of the secondary parent in single-label predictions. Residual subtraction and independent breed scoring help identify less dominant traits.
- **Lookalike breeds and Top-K matching:** Visually similar breeds, such as Huskies and Malamutes, can crowd out a true parent in strict Top-1 or Top-2 rankings. Top-3 predictions and functional-group mapping may improve label matching.
- **Uncertain samples:** Some photos remain ambiguous due to pose, lighting, occlusion, or weak secondary-parent traits. High-uncertainty cases should be deferred for human review rather than reported as confident predictions.
- **Label and vocabulary limits:** The mixed-breed labels come from external web sources rather than DNA tests. Results also depend on whether the evaluation involves the 24-parent vocabulary or a broader breed vocabulary, so they should not be interpreted as verified ancestry estimates.

## Lessons Learned and Future Work
**Lessons we learned:**

- Pretrained visual features significantly improve classification performance.
- Single-label classification is limited for mixed-breed dogs since dominant traits can crowd out the secondary parent. Independent scoring, two-stage scoring, and AKC functional grouping provide distinct prediction formats.

**Future work:**

- Evaluate the system on a larger dataset with DNA-verified ancestry labels.
- Study how shelter staff and adopters interpret Top-K and functional-group predictions, and route uncertain cases to human review in real adoption workflows.

### Additional evaluation considerations

Potential duplication between Stanford Dogs test images and ImageNet pretraining images remains unresolved. Several configurations were assessed on the same external mixed-breed collection. Further evaluation on an independent dataset would help assess generalization.

Image-based predictions do not establish genetic ancestry, individual temperament, or specific care requirements.

## Project Resources

- [Team repository](https://github.com/BobbyPeng123/cv-dog-breed-classification)
- [Ten-breed classification](docs/ten-breed-comparison.md)
- [Backbone comparison](docs/backbone-ablation.md)
- [Mixed-breed pilot](docs/mixed-breed-top2-pilot.md)
- [Research references](docs/references.md)
- [Stanford Dogs Dataset](https://vision.stanford.edu/aditya86/ImageNetDogs/)
- [External mixed-breed dataset](https://github.com/luciaharley/pytorch-dog-classifier)
