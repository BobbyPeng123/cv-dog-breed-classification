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

## Problem Statement
The goal of this project is to build a dog breed recognition system. Given a photo of a dog, the system estimates the most likely breed or combination of breeds based on its appearance. The system is designed to help animal shelters better understand a dog's possible breed, so they can provide adopters with more accurate expectations and adoption recommendations.

There are three main challenges in building this system:
1. Some dog breeds have very similar physical characteristics. For example, Siberian Huskies and Alaskan Malamutes can be difficult to tell apart.
2. Even dogs of the same breed can look quite different depending on their pose, lighting, and background.
3. For mixed-breed dogs, one breed's characteristics can be much more noticeable than the others, making the less dominant breed harder to identify.

## Motivation
We conducted this research because the appearance of mixed-breed dogs in shelters can give adopters the wrong expectations. As a result, some dogs may be returned when adopters realize that their behavior and needs do not match those expectations. For example, a dog may look like a Labrador but have substantial Husky ancestry. An adopter might expect a calm and loyal companion, while the dog may actually be very energetic and require much more time and effort to care for.

By making more informative predictions for mixed-breed dogs, we hope our system can help shelters set realistic expectations, provide better care recommendations, and reduce the chance that dogs are returned.

## Datasets
Our dataset is divided into two categories: purebred dogs and mixed-breed dogs.

**Purebred dogs**: We used a public Stanford Dogs dataset for training. Each image has only one breed label. For the purebred baseline model, we used 1,206 training images, 259 validation images, and 258 test images. For fine-tuning the VLM adapter, we used approximately 1,900 images.

**Mixed-Breed dogs**: We used an external mixed-breed dog dataset containing 399 images across 20 crossbreed types made up of 24 parent breeds. Each image is labeled with two parent breeds.

## Approach
To recognize breeds from a single photo, especially for mixed-breed dogs, we explore both training-free vision-language methods and two-stage multimodal retrieval with reranking. Standard single-label classifiers assign probability to one class, so a dominant parent can overshadow the secondary parent in a mixed-breed image.

Our training-free approach uses SigLIP for independent breed scoring instead of mutually exclusive Softmax probabilities. Feature residual subtraction reduces the dominant Top-1 direction and helps expose secondary-parent traits. We also test a two-stage pipeline in which a fine-tuned SigLIP2 model proposes likely breed pairs and a frozen Qwen3-VL model reviews the candidates alongside their combined scores. Finally, we map fine-grained breed predictions into six AKC functional groups to make the output more useful for shelters.

## Implementation
- **Purebred and baseline models:** We train purebred classification baselines on a 1,206-image training split, with 259 validation and 258 test images. We also use 4,250 purebred images for 24-breed CNN fine-tuning and approximately 1,900 Stanford Dogs images for VLM adapter tuning.
- **Evaluation protocol:** We evaluate on 399 valid mixed-breed photos covering 20 crossbreed types and 24 parent breeds. Both@K measures whether both parent breeds appear in the Top-K predictions, while One@K measures whether at least one parent appears.
- **Training-free residual decoupling:** We combine SigLIP-SO400M-384 prompt ensembling and horizontal-flip test-time augmentation with CLIP ViT-L/14 feature fusion. We subtract the Top-1 breed direction from the image representation and rerank the remaining candidates.
- **Two-stage VLM pipeline:** A fine-tuned SigLIP2 adapter ranks candidate pairs across the 24 parent breeds. We shortlist the top six pairs for each image, ask frozen Qwen3-VL to review them, and fuse the two models' scores.
- **Shelter-oriented grouping:** We map the 24 parent breeds into six AKC functional categories and measure both-parent and one-parent recovery at Top-2 and Top-3.

## Results
- **Baselines and negative controls:** On the 399 mixed-breed images, single-label CNN baselines reach at most 26.07% Both@2. Direct Qwen-VL prompting reaches 14.79% Both@2, while pixel-level Mixup fine-tuning reaches 23.31% Both@2.
- **Training-free residual decoupling:** Independent scoring with residual subtraction and feature fusion raises both-parent Top-3 recovery from 38.10% to 57.39%.
- **Two-stage SigLIP2 and Qwen3-VL:** The fine-tuned SigLIP2 pipeline with Qwen3-VL review reaches 50.38% Both@2, 91.23% One@2, and 66.67% Both@3 on the 399 mixed-breed images, compared with 46.87% Both@2 for the frozen baseline.
- **AKC functional groups:** Mapping predictions into six AKC groups reaches 76.94% Both@3 and 99.75% One@3. This coarser output can better support practical descriptions of likely size, energy level, and care needs.

## Problems Encountered
- **Dominant-parent suppression:** Prominent traits from one parent, such as coat texture or color, often suppress evidence of the secondary parent in single-label predictions. Residual subtraction and independent breed scoring help recover less dominant traits.
- **Lookalike breeds and Top-K coverage:** Visually similar breeds, such as Huskies and Malamutes, can crowd out a true parent in strict Top-1 or Top-2 rankings. Top-3 predictions and functional-group mapping provide more useful coverage.
- **Uncertain samples:** Some photos remain ambiguous because of pose, lighting, occlusion, or weak secondary-parent traits. High-uncertainty cases should be deferred for human review rather than presented as confident predictions.
- **Label and vocabulary limits:** The mixed-breed labels come from external web sources rather than DNA tests. Results also depend on whether evaluation uses the 24-parent vocabulary or a broader breed vocabulary, so they should not be interpreted as verified ancestry estimates.

## Lessons Learned and Future Work
**Lessons we learned:**

- Pretrained visual features significantly improve classification performance.
- Single-label classification is limited for mixed-breed dogs because dominant traits can crowd out the secondary parent. Independent and two-stage scoring, together with AKC functional groups, provides more useful predictions.

**Future work:**

- Evaluate the system on a larger dataset with DNA-verified ancestry labels.
- Study how shelter staff and adopters use Top-K and functional-group predictions, and route uncertain cases to human review in real adoption workflows.





