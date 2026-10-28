# Four-retriever experiments: reproduction and limitations

This four-breed, 400-image study is separate from the team's
ten-breed split. Do not merge the partitions or present their
scores as measurements from the same test set.

## Provenance

Dataset: https://huggingface.co/datasets/maurice-fp/stanford-dogs
Revision: ee102b9a35f00829e65bdad7cda8adcfa185b400
Manifest SHA256:
d3893d4be1664e40929a0eef5dfcfa149e87b9a8c3acf2b042356bdb50e4bdde

Model: https://huggingface.co/onnxmodelzoo/mobilenetv2-12
Revision: 23a2a25eaaa6fcd61865414c8a1acf13dda66b7a
Model SHA256:
c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5

Selection seed: 566.
Per breed: 64 train, 16 validation, 20 test.
The third-party mirror has not been independently reconciled
with Stanford's dataset annotation and split lists.

No original dog photos or pretrained weights are included.
Review applicable upstream licenses before redistribution.

## A. Verify archived results offline

Use Python 3.13 and requirements.txt. From this module
directory, with the environment activated, run:

```powershell
python scripts/validation_statistics.py workspace
```

This checks the manifest, matched validation predictions and
paired statistics. It does not train a model or verify images.

The workspace contains archived experiment results.
Do not use it for a fresh model-training run, because some
scripts intentionally refuse to overwrite existing results.

## B. Attempt a fresh reproduction

Use a separate empty directory outside the Git repository.
Set S to this module's scripts directory, W to the new
workspace, and D to the mirror image directory.

```powershell
$S = 'C:\path-to-module\four_retrievers\scripts'
$W = 'C:\separate-workspace\four-retriever-run'
$D = Join-Path $W 'iv_m_runtime\stanford_dogs_mirror'

New-Item -ItemType Directory -Path $D -Force | Out-Null

python "$S\prepare_subset_400.py" $D $W
python "$S\hog_svm_baseline.py" $W "$W\iv_m_candidate_split_400.csv" $D
python "$S\feature_ablation.py" $W $D
python "$S\pretrained_smoke_pinned.py" $W $D "$W\smoke.txt"
python "$S\pretrained_features_v2.py" $W
python "$S\imagenet_overlap_audit.py" $W
python "$S\validation_statistics.py" $W
python "$S\validation_report_figure.py" $W
python "$S\build_evidence_fixed.py" $W $D
```

Use the same Python environment throughout.
Image preparation may require downloading files from the pinned
third-party mirror. The preparation script checks that the
new manifest exactly matches the archived SHA-256.

The model and ImageNet class-index files are hash-checked.
This entire fresh workflow has not been independently
re-executed. Do not describe it as a completed fresh rerun.

Figures can depend on fonts and PNG encoding. Existing
figures are checked using decoded RGB pixels; differences
in system fonts may still produce different pixels.

## Recorded outcomes and limitations

HOG held-out test: 23/80 (28.75%), macro-F1 0.286838.

Separate validation results, 64 images:
HOG 21/64; HSV 27/64; HOG+HSV 26/64;
MobileNetV2 embeddings plus SVM 61/64;
restricted original ImageNet head 62/64.

These are different evaluation stages. The original test
was examined before later exploratory analyses.

All four breeds occur in ImageNet-1K supervised training.
Possible image-level overlap remains unresolved.
High pretrained accuracy is not novel-class transfer evidence.

Standalone HOG and fused HOG+HSV use different normalization;
the comparison is between pipelines, not a controlled causal
effect of color alone.

The data report's "Model training: not performed" describes
the data-preparation stage before classifier training.
Independent external evaluation is still incomplete.

Background: Dalal and Triggs (2005); Khosla et al. (2011);
Sandler et al. (2018).
