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
- [Evaluation Limitations](#evaluation-limitations)
- [Lessons Learned and Future Work](#lessons-learned-and-future-work)
- [Project Resources](#project-resources)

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
To recognize breeds from a single photo—especially for mixed-breed dogs—we explore both **training-free vision-language methods** and a **two-stage multimodal retrieval and reranking pipeline**. Standard single-label classifiers use Softmax to force probability mass onto one class, which often causes a visually dominant parent to overshadow the secondary parent in mixed-breed images.

1. **Training-Free Residual Decoupling:** We switch from mutually exclusive Softmax classifiers to Sigmoid-based contrastive vision-language models (**SigLIP**), allowing each breed to be scored independently. To further surface secondary-parent traits, we apply **feature residual subtraction**, removing the dominant Top-1 breed direction from the image embedding before reranking the remaining candidates.
2. **Two-Stage VLM Retrieval and Reranking:** We fine-tune a lightweight **SigLIP2** adapter to shortlist the top candidate breed pairs, then pass those candidates to a frozen **Qwen3-VL** model for visual-semantic verification and score fusion.
3. **Shelter-Oriented Functional Grouping:** Because fine-grained breed identification has an inherent visual ceiling, we map the 24 parent breeds into **six AKC functional groups**, as well as size and coat categories, to provide practical guidance on energy level and daily care needs.

![Qualitative Case Study: Dominant-Parent Suppression and Lookalike Confusion](images/fig_case_study_grid.png)
*Figure 1: Qualitative examples from EfficientNet-B0 on mixed-breed photos. While golden_labrador and mal_shi recover both parents in Top-2, labradoodle is dominated by standard poodle (96.4%), and pomsky has Siberian Husky (96.2%) paired with lookalike Malamute (2.6%) instead of Pomeranian.*

```text
Input image -> SigLIP2 Top-6 candidate pairs -> Qwen3-VL forward/reverse review -> score fusion -> final breed pair
```
*Figure 2: Overview of the two-stage SigLIP2 and Qwen3-VL pipeline.*

## Implementation
- **Purebred and Baseline Models:** We train purebred classification baselines on a 1,206-image training split, with 259 validation and 258 test images. For 24-breed mixed-dog evaluation, we fine-tune six supervised CNN/ViT backbones (**MobileNetV2, ResNet18, ResNet50, EfficientNet-B0, ConvNeXt-Tiny, and ViT-B/16**) on 4,250 Stanford Dogs purebred images using Cross-Entropy for five epochs. We also test pixel-level Mixup with Binary Cross-Entropy as a negative control.
- **Evaluation Protocol:** We evaluate on **399 valid mixed-breed photos** covering 20 crossbreed types and 24 parent breeds. **Both@K** measures whether both true parent breeds appear in the Top-K predictions, accounting for sub-breed equivalence such as toy, miniature, and standard poodle. **One@K** measures whether at least one parent appears.
- **Training-Free Residual Decoupling:** We combine **SigLIP-SO400M-384**, using five-template prompt ensembling and horizontal-flip test-time augmentation, with **CLIP ViT-L/14** feature fusion. Given an L2-normalized image embedding `v` and the Top-1 breed text embedding `t1`, we compute `v_res = normalize(v - lambda * (v dot t1) * t1)` with `lambda = 0.5`, then rerank all remaining candidates using cosine similarity against `v_res`.
- **Two-Stage VLM Pipeline:** We fine-tune a lightweight **SigLIP2 adapter with 43,648 trainable parameters** on **1,919 single-label purebred photos** from Stanford Dogs. At inference time, the model scores both the full image and a dog crop against all 276 possible pairs of the 24 parent breeds and shortlists the **Top-6 pairs**. A frozen **Qwen3-VL** model reviews those candidates in both **forward and reverse order** to reduce position bias, and we fuse both models' scores to select the final pair.
- **Shelter-Oriented Grouping and Abstention:** We map the 24 parent breeds into six AKC functional categories—Sporting, Working, Toy, Herding, Non-Sporting, and Hound/Terrier—and evaluate entropy-based **selective abstention**, deferring the most uncertain predictions to human review.

## Results
### Preliminary Feasibility Check (Purebred Baselines and 60-Image Pilot)

Before scaling to the full mixed-breed benchmark, we ran a preliminary feasibility study on a 10-breed purebred subset from Stanford Dogs and a 60-image mixed-breed pilot. Comparing handcrafted features (HOG + SVM) against pretrained CNN features (MobileNetV2, ResNet18, and EfficientNet-B0), alongside randomly initialized controls, confirmed that pretrained visual representations substantially outperform classical features on fine-grained breed recognition. However, the 60-image pilot immediately revealed that single-label classifiers struggle to recover both parents on mixed breeds, motivating our 399-image benchmark and multimodal approaches below.

| Preliminary Experiment | Key Result |
| :--- | :--- |
| HOG + SVM (10 purebreds) | 20.54% accuracy |
| Random-Init ResNet18 (3-seed mean) | 21.83% accuracy |
| Pretrained EfficientNet-B0 (10 purebreds) | 92.64% accuracy |
| 60-Image Mixed-Breed Pilot (Best: ResNet18) | 56.7% Both@2 / 73.3% Both@3 |

Pretraining produced a massive gain on purebred recognition, but strong purebred accuracy did not translate into reliable recovery of both parents on mixed-breed images.

### 1. Training-Free Progression and Negative Controls (399 Mixed-Breed Images)

| Stage / Method | Vocab | Both@2 | Both@3 | One@2 | One@3 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Stage 0: Supervised CNN Baseline (EfficientNet-B0) | 120-Breed | 4.51% | 10.53% | — | — |
| Stage 1: Supervised CNN Pretrained (EfficientNet-B0) | 24-Breed | 26.07% | 38.10% | 83.21% | 88.97% |
| Stage 1 (Control): Supervised CNN Purebred CE | 24-Breed | 22.06% | 38.10% | 80.70% | 86.97% |
| Negative Control: Direct Qwen2.5-VL-3B Prompting | 24-Breed | 14.79% | — | — | — |
| Negative Control: Pixel-Level Mixup + BCE | 24-Breed | 22.81% | 35.09% | — | — |
| Training-Free: SigLIP-SO400M-384 (Prompt Ensemble) | 24-Breed | 38.10% | 55.39% | 91.48% | 96.74% |
| **Training-Free: SigLIP + CLIP Fusion + Residual (lambda=0.5)** | **24-Breed** | **37.59%** | **57.39%** | **90.73%** | **95.74%** |

![Five-Paradigm Comparison on 24-Breed Vocabulary](images/fig_24breed_5paradigms_summary.png)
*Figure 3: Comparison across five modeling paradigms on the 399 mixed-breed test set.*

### 2. Two-Stage SigLIP2 and Qwen3-VL Pipeline (399 Mixed-Breed Images)

| Configuration | Both@2 | One@2 | Both@3 |
| :--- | :---: | :---: | :---: |
| Frozen SigLIP2 + Qwen3-VL (Baseline) | 46.87% | 89.72% | 62.16% |
| **Purebred Fine-Tuned SigLIP2 + Qwen3-VL** | **50.38%** | **91.23%** | **66.67%** |

*Note: Results above are from our two-stage experiment run; repository artifacts and scripts are currently being consolidated.*

### 3. Practical Shelter Impact: AKC Functional Groups and Selective Abstention

- **AKC 6 Functional Groups:** Mapping predictions into six AKC groups raises accuracy to **76.94% Both@3** and **99.75% One@3**, with strong recall across major shelter categories, including Sporting at 91.3%, Working at 90.6%, and Toy at 89.2%.
- **Auxiliary Care Attributes:** Grouping by physical care traits achieves **87.97% Both@3 / 99.50% One@3** for **Size** and **96.99% Both@3 / 100.00% One@3** for **Coat** type.
- **Why Top-3 Matters:** On visually confounded crosses such as **Pomsky** (Pomeranian and Siberian Husky), lookalike Malamutes frequently take the second slot. Expanding from Top-2 to Top-3 raises Pomsky both-parent recall from **15% to 75%**.
- **Selective Abstention:** Using prediction entropy to defer the **30% most uncertain samples** to manual review raises **One@2** on the remaining 70% from 89.97% to **96.06%**, and raises **Both@3** from 52.38% to **57.35%**.

![AKC 6 Functional Group Recall](images/fig_akc_group_recall.png)
*Figure 4: Top-3 recall across the six AKC functional groups on the 399 mixed-breed images.*

![Selective Prediction with Entropy-Based Abstention](images/fig_selective_prediction.png)
*Figure 5: Coverage-performance trade-off when high-entropy predictions are deferred for human review.*

### Key Findings

- **Vocabulary scope matters:** Narrowing EfficientNet-B0 from the full 120-breed vocabulary to the 24 relevant parent breeds boosts Both@2 from 4.51% to 26.07%.
- **Standard fine-tuning is not automatically better:** Purebred Cross-Entropy (22.06%) and pixel-level Mixup (22.81%) both underperform the pretrained 24-breed baseline (26.07%).
- **Direct multimodal prompting is weak without retrieval:** Prompting Qwen2.5-VL directly reaches only 14.79% Both@2.
- **Residual decoupling primarily helps Top-3 recovery:** Subtracting the Top-1 direction lifts Both@3 from 55.39% to 57.39%, with a minor trade-off on Both@2 (38.10% to 37.59%).
- **Coarser care attributes are far more reliable:** Mapping breeds to AKC groups (76.94% Both@3 / 99.75% One@3), size, and coat type is much more dependable for shelter workflows than exact breed pairs.
- **Selective abstention creates a practical safety net:** Deferring the 30% most uncertain cases to human review raises One@2 on the remaining 70% from 89.97% to 96.06%.

## Problems Encountered
- **Dominant-Parent Suppression:** Prominent traits from one parent—such as coat texture or ear shape—often overwhelm evidence of the secondary parent in single-label classifiers. Switching to independent scoring with SigLIP and residual subtraction helps recover secondary-parent signals.
- **Boundary Condition of Residual Subtraction:** Residual subtraction relies on an accurate Top-1 prediction. In the broader **120-breed vocabulary**, where Top-1 accuracy is much lower, subtracting an incorrect Top-1 direction degrades Both@3 from 17.04% to 12.03%.
- **Lookalike Breeds and Top-K Coverage:** Visually similar breeds, such as Huskies and Malamutes, can crowd out a true parent in strict Top-1 or Top-2 rankings, making Top-3 outputs and AKC functional grouping more reliable in practice.
- **Uncertain Samples and Non-DNA Labels:** Web-sourced mixed-breed labels rely on owner or breeder reports rather than DNA tests. Ambiguous photos caused by pose, lighting, or weak secondary traits still require human review through selective abstention rather than overconfident predictions.

## Evaluation Limitations

- **Exploratory Tuning on the 399-Image Set:** Multiple prompt templates, fusion weights, and residual strengths were compared on the same 399-image collection. These numbers should therefore be interpreted as exploratory comparisons rather than performance on an independently held-out final test set.
- **Historical Aggregate Exports:** Some earlier VLM runs retained only aggregate summary metrics rather than full per-image logs, which limits sample-level recomputation for those specific baselines.

## Lessons Learned and Future Work
**Lessons we learned:**

- Pretrained visual features significantly improve classification performance.
- Single-label classification is limited for mixed-breed dogs because dominant traits can crowd out the secondary parent. Independent and two-stage scoring, together with AKC functional groups, provides more useful predictions.

**Future work:**

- Evaluate the system on a larger dataset with DNA-verified ancestry labels.
- Study how shelter staff and adopters use Top-K and functional-group predictions, and route uncertain cases to human review in real adoption workflows.

## Project Resources

- **GitHub Repository:** [BobbyPeng123/cv-dog-breed-classification](https://github.com/BobbyPeng123/cv-dog-breed-classification)
- **Main Benchmark Entry Point:** [`src/run_mixed_breed_benchmark.py`](https://github.com/BobbyPeng123/cv-dog-breed-classification/blob/main/src/run_mixed_breed_benchmark.py)
- **Benchmark Configuration:** [`configs/mixed_breed_benchmark.json`](https://github.com/BobbyPeng123/cv-dog-breed-classification/blob/main/configs/mixed_breed_benchmark.json)
- **399-Image Benchmark Metrics:** [`results/mixed_breed_benchmark/exploratory-export-399/metrics.json`](https://github.com/BobbyPeng123/cv-dog-breed-classification/blob/main/results/mixed_breed_benchmark/exploratory-export-399/metrics.json)
- **399-Image Sample-Level Predictions:** [`results/mixed_breed_benchmark/exploratory-export-399/predictions.csv`](https://github.com/BobbyPeng123/cv-dog-breed-classification/blob/main/results/mixed_breed_benchmark/exploratory-export-399/predictions.csv)
- **Datasets:** [Stanford Dogs Dataset](https://vision.stanford.edu/aditya86/ImageNetDogs/) for purebred training and the [external mixed-breed dataset](https://github.com/luciaharley/pytorch-dog-classifier) for evaluation.





