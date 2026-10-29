# Frozen-backbone and pretraining ablation

## Completed results

All 12 planned runs completed on CPU: three pretrained backbones and three randomly initialized frozen ResNet18 seeds, each evaluated separately on both studies. The ten-breed MobileNet rerun matches all 259 archived test predictions exactly. All recorded metrics, top-3 rankings, and confusion matrices passed independent recomputation from saved predictions. No convergence warnings were recorded.

The ten-breed table below excludes the one recovered-image test identity whose bytes also appear in the final fit. The original 259-image accuracies remain available for comparison: MobileNetV2 88.42%, ResNet18 88.42%, and EfficientNet-B0 92.66%.

| Frozen features + SVM | Ten-breed test accuracy, n=258 | Macro-F1 | Top-3 accuracy |
| --- | ---: | ---: | ---: |
| MobileNetV2 pretrained | 88.37% | 0.8803 | 98.45% |
| ResNet18 pretrained | 88.37% | 0.8788 | 99.61% |
| EfficientNet-B0 pretrained | **92.64%** | **0.9255** | 99.22% |
| ResNet18 random, three-seed mean | 21.83% | 0.2076 | 47.03% |

| Frozen features + SVM | Four-retriever validation accuracy, n=64 | Macro-F1 | Top-3 accuracy |
| --- | ---: | ---: | ---: |
| MobileNetV2 pretrained, new Torchvision reference | 92.19% | 0.9167 | 100% |
| ResNet18 pretrained | 95.31% | 0.9519 | 100% |
| EfficientNet-B0 pretrained | 93.75% | 0.9349 | 100% |
| ResNet18 random, three-seed mean | 45.83% | 0.4327 | 88.02% |

Random-control accuracy sample SD is 0.22 percentage points on the 258-image ten-breed test and 1.80 points on four-retriever validation. These describe variation across three fixed network initializations, not dataset uncertainty. The old four-retriever ONNX result, 61/64, remains a separate pipeline result and is not the new MobileNet reference.

EfficientNet-B0 is the recommended candidate for the next fine-tuning comparison: its ten-breed **validation** accuracy is 93.82% and macro-F1 is 0.9376, ahead of MobileNet's 88.03% / 0.8795 and ResNet18's 89.96% / 0.9002. This recommendation is supported by validation, rather than selecting from test scores. On the duplicate-filtered test, EfficientNet corrects 13 MobileNet errors and introduces two new errors, a net 11-image gain. Its accuracy difference is 4.26 percentage points with a paired bootstrap 95% interval of [1.55, 7.36] and an unadjusted exact McNemar p-value of 0.00739. These are exploratory, fixed-split comparisons with the pretraining limitations below; they do not establish a universal ranking.

The largest net per-breed gains over MobileNet are three additional correct images each for Cardigan, Pembroke, and malamute; Siberian husky loses one. ResNet18 ties MobileNet's top-1 accuracy but improves top-3, which is relevant to the project's interest in multiple plausible breed predictions. Four-retriever differences are only one or two images and the paired intervals include zero, so this small validation set does not establish a clear backbone winner.

![Frozen-backbone accuracy comparison](../results/backbone_ablation/backbone_accuracy.png)

Evidence: [full summary](../results/backbone_ablation/summary.csv), [paired comparisons](../results/backbone_ablation/paired_comparisons.csv), [random-seed summary](../results/backbone_ablation/random_seed_summary.csv), [independent evidence audit](../results/backbone_ablation/validation_audit.json), [data verification](../results/backbone_ablation/data_verification.json), and [exportable PDF figure](../results/backbone_ablation/backbone_accuracy.pdf). Individual run directories under `results/backbone_ablation/{ten_breed,four_retrievers}/` contain metadata, input hashes, C sweeps, scored predictions, and confusion matrices. Features, raw images, and weights remain outside Git.

## Question and fixed design

Does the existing MobileNetV2 result depend on its particular feature extractor, and how much does ImageNet pretraining contribute? The model list and evaluation protocol in [the configuration](../configs/backbone_ablation.json) were fixed before evaluating new models.

Compare frozen MobileNetV2 `IMAGENET1K_V2`, ResNet18 `IMAGENET1K_V1`, EfficientNet-B0 `IMAGENET1K_V1`, and randomly initialized frozen ResNet18. Use random initialization seeds 100, 101, and 102; fit a downstream SVM for every variant. The pretrained networks are not fine-tuned. Random frozen features are not end-to-end training from scratch.

All variants use one transform: EXIF transpose, RGB conversion, shorter-side resize to 232 with bilinear interpolation, center crop to 224, and ImageNet normalization. This matches the existing ten-breed MobileNet preset. It controls input preprocessing but intentionally differs from ResNet18 and EfficientNet-B0's native presets. Consequently this is a comparison under shared preprocessing, not a search for each model's best configuration. Architecture, pretrained training recipe, and embedding dimension still differ.

ResNet18 already has official ImageNet pretrained weights; changing to it does not require scratch training. EfficientNet-B0 supplies a second compact architecture with a different feature extractor. The official model documentation describes the available weights and their native transforms: [ResNet18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html), [EfficientNet-B0](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html), [MobileNetV2](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v2.html).

## Separate evaluation protocols

| Study | Training / validation / test | Classifier | New evaluation |
| --- | --- | --- | --- |
| Ten breeds | 1,206 / 259 / 259 | StandardScaler + LinearSVC; C in 0.001, 0.01, 0.1, 1, 10 | Select C on validation, refit train+validation, evaluate fixed variants on test |
| Four retrievers | 256 / 64 / 80 | Per-image L2 normalization + LinearSVC; C in 0.01, 0.1, 1, 10 | Train on training only, select and report on validation; exploratory |

The four-retriever runner never reads its test image files. Its new Torchvision MobileNet baseline is separate from the archived ONNX MobileNet result, because the weight identity and preprocessing implementation differ. Neither archived output directory is overwritten. A separate SVM is fitted for every study and variant. Test scores are not used to select architectures or revise this fixed list.

Before evaluating ten-breed models, hashing the recovered mirror images found one exact-byte duplicate: validation `n02113186-Cardigan/n02113186_11400.jpg` and test `n02113186-Cardigan/n02113186_1030.jpg`. Because final fitting includes validation, the reproduced 259-image evaluation contains one fit/evaluation duplicate. Historical image bytes were not recorded, so the archived run's byte-level overlap cannot be independently proved. The runner rejects duplicates by default. An explicit ten-breed audit option preserves the original comparison and additionally reports `test_without_fit_duplicates` on the remaining 258 images, using the same fitted classifier. This sensitivity analysis removes known exact-byte fit/evaluation overlap; it does not establish the absence of near-duplicates or pretraining overlap. The model list and tuning protocol remain unchanged. See [the duplicate audit](../results/backbone_ablation/duplicate_image_audit.json).

## Existing evidence and limitations

The archived ten-breed predictions reproduce HOG accuracy 54/259 (20.85%) and MobileNet accuracy 229/259 (88.42%). The archived four-retriever MobileNet score is 61/64 (95.31%) on validation, whereas its HOG 23/80 (28.75%) is a test score. Those scores must not be combined into one same-test comparison.

The two manifests share 200 breed-plus-filename identities. In particular, 27 four-retriever test images and 23 four-retriever validation images appear in ten-breed training. Therefore the studies are not independent external evaluations, and a classifier or fine-tuned backbone trained on one must not be transferred into evaluation on the other. The ten-breed manifest lacks original image hashes, so this overlap statement is based on names, not a historical byte-level comparison.

Stanford Dogs was assembled from ImageNet images and annotations. The target breeds overlap ImageNet supervised categories, and image-level pretraining overlap remains unresolved. These results describe reuse of pretrained features on these subsets; they do not establish transfer to unseen breeds or uncontaminated external images. See the [dataset paper](https://people.csail.mit.edu/khosla/papers/fgvc2011.pdf) and the existing [four-retriever limitations](../experiments/four_retrievers/README.md).

## Data and runtime provenance

This machine initially had neither image subset. The official Stanford download endpoint was unavailable during setup, so acquisition uses the same pinned third-party mirror as the four-retriever study: `maurice-fp/stanford-dogs`, revision `ee102b9a35f00829e65bdad7cda8adcfa185b400`. Four-retriever train/validation images must match the archived SHA-256 values. Ten-breed images are matched by breed and filename and checked against the pinned mirror's hashes; without original ten-breed image hashes, exact historical byte identity is not established. Acquisition must fail on missing or ambiguous images rather than silently changing a split.

The primary mirror lacks 144 required ten-breed files. They were recovered by exact breed/filename from `ksaml/Stanford_dogs`, revision `ba7ca26018707ce23888317f1e312a02882307e2`, with LFS SHA-256, size, and image-decoding checks. All 200 overlapping image identities checked between these two mirrors had matching hashes. The union of primary and supplemental provenance covers all 1,724 ten-breed and 320 four-retriever inputs. The primary acquisition's incomplete status is retained to show why the fallback was required.

The local GPU was occupied. Heron and CHTC had no reusable authenticated connection. A CPU benchmark of random ResNet18 at batch size 16 with four threads processed 80 synthetic images in 0.787 seconds, approximately 102 images/second. This is an inference-only setup measurement, not end-to-end dataset timing or an accuracy result. CPU execution avoids waiting for remote login for this small frozen-feature comparison. Full fine-tuning would warrant a separate GPU run.

## Follow-up experiments

After the fixed comparison, the most informative inexpensive extension is a validation learning curve using stratified 25%, 50%, and 100% training subsets with several sampling seeds and cached frozen features. It measures label efficiency rather than adding many architectures. RGB versus replicated grayscale is another controlled extension, especially for the retrievers.

End-to-end scratch training versus partial fine-tuning should be a separate matched-budget study, with the same architecture, augmentation, training schedule, and validation-based selection. Do not present the random frozen control as that experiment. Avoid choosing further hyperparameters based on the already inspected test set.

## Reproduction

Use Python 3.12 and an isolated environment. This is the CPU environment used here; the old Torch version should not be assumed compatible with an RTX 5090 CUDA run.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu 'torch==2.2.2+cpu' 'torchvision==0.17.2+cpu'
.venv/bin/python -m pip install -r requirements-backbone-ablation.txt
.venv/bin/python scripts/prepare_backbone_data.py
```

The acquisition wrapper records both pinned mirrors, verifies complete coverage, and reports duplicates without rewriting either study's split. For already downloaded images, use `scripts/prepare_backbone_data.py --verify-only` to check the local union without downloading.

The commands below write a fresh reproduction under ignored `outputs/` and a separate ignored feature cache. The runner refuses to overwrite existing run directories. All model variants share preprocessing and the fixed study-specific classifier protocol. The random seeds vary network initialization, not the data split.

```bash
.venv/bin/python src/run_backbone_ablation.py --study ten_breed --images data/raw/backbone_ablation/ten_breed --seed 100 --threads 4 --device cpu --allow-duplicate-images --output-root outputs/backbone_reproduction/results --cache-root data/features/backbone_reproduction
.venv/bin/python src/run_backbone_ablation.py --study four_retrievers --images data/raw/backbone_ablation/four_retrievers --seed 100 --threads 4 --device cpu --output-root outputs/backbone_reproduction/results --cache-root data/features/backbone_reproduction
for seed in 101 102; do
  .venv/bin/python src/run_backbone_ablation.py --study ten_breed --images data/raw/backbone_ablation/ten_breed --models resnet18_random --seed "$seed" --threads 4 --device cpu --allow-duplicate-images --output-root outputs/backbone_reproduction/results --cache-root data/features/backbone_reproduction
  .venv/bin/python src/run_backbone_ablation.py --study four_retrievers --images data/raw/backbone_ablation/four_retrievers --models resnet18_random --seed "$seed" --threads 4 --device cpu --output-root outputs/backbone_reproduction/results --cache-root data/features/backbone_reproduction
done
.venv/bin/python scripts/summarize_backbone_ablation.py --results-root outputs/backbone_reproduction/results --plot
```

To independently validate the committed predictions and metrics without downloading images or rerunning models:

```bash
.venv/bin/python scripts/summarize_backbone_ablation.py --output-dir outputs/backbone_evidence_audit --plot
.venv/bin/python -m unittest discover -s tests -v
```

The evidence audit recomputes accuracy, macro-F1, top-3, and confusion matrices from scores and labels; checks sample identities, C selection, and duplicate exclusions; and reports paired comparisons. Bootstrap intervals are conditional on the fitted models and fixed evaluation samples. All paired comparisons are exploratory and unadjusted for multiple comparisons. Random-seed sample SD describes initialization variability and is not a confidence interval for generalization performance.
