# Mixed-Breed Benchmark

## Scope

This benchmark converts the exploratory `Untitled2.ipynb` workflow into repository-managed Python experiments. It evaluates whether ranked predictions recover two externally assigned breed labels. The source labels are search-derived categories, not DNA-, pedigree-, or owner-verified ancestry.

The existing 60-image mixed-breed pilot remains a separate experiment. This benchmark uses every resolvable row from the external 400-row collection and records the actual evaluated sample count instead of assuming that 399 files are available.

## Experiments

The single command-line entry point supports five experiment names:

- `imagenet`: pretrained torchvision classifier heads under 120-dog-class and source-parent vocabularies;
- `vlm`: CLIP and SigLIP zero-shot rankings with prompt ensembling and optional flip augmentation;
- `fusion`: linear score fusion and residual ranking with two configured VLMs;
- `qwen`: optional Qwen image-to-text output and deterministic breed-name parsing;
- `finetune`: optional EfficientNet controls trained with cross-entropy or Mixup plus binary cross-entropy.

Qwen and fine-tuning are optional controls. They are never invoked by another experiment.

## Data preparation

Download the external annotations and images at the revision recorded in `configs/mixed_breed_benchmark.json`. Place them at:

```text
data/external/mixed_breed_benchmark/mixed_breeds.csv
data/external/mixed_breed_benchmark/mixed_breeds/
```

One reproducible download sequence is:

```bash
mkdir -p data/external/mixed_breed_benchmark
curl -L \
  https://raw.githubusercontent.com/luciaharley/pytorch-dog-classifier/ceab423a7d9a4049da2a2f42548df639c395a2c5/mixed_breeds.csv \
  -o data/external/mixed_breed_benchmark/mixed_breeds.csv
curl -L \
  https://raw.githubusercontent.com/luciaharley/pytorch-dog-classifier/ceab423a7d9a4049da2a2f42548df639c395a2c5/mixed_breeds.zip \
  -o data/external/mixed_breed_benchmark/mixed_breeds.zip
unzip data/external/mixed_breed_benchmark/mixed_breeds.zip \
  -d data/external/mixed_breed_benchmark
shasum -a 256 \
  data/external/mixed_breed_benchmark/mixed_breeds.csv \
  data/external/mixed_breed_benchmark/mixed_breeds.zip
```

The expected SHA-256 values are stored in the configuration. Stop before running the benchmark if either value differs.

The annotation file must contain `breed`, `parent_1`, `parent_2`, and `filename` columns. The loader keeps annotation order, records missing images and unmatched labels, and derives the sample count from resolved files.

The optional fine-tuning experiment also requires the Stanford Dogs `Images` directory at:

```text
data/external/stanford_dogs/Images/
```

These data directories are ignored by Git. Review the source terms before redistributing any image.

## Environment

Create a dedicated environment and install the benchmark requirements. Select the PyTorch build appropriate for the machine when the default package is unsuitable:

```bash
python -m pip install -r requirements-mixed-breed-benchmark.txt
```

The unit tests require only NumPy and do not download model weights. VLM and Qwen runs require Transformers model downloads. Full Qwen and fine-tuning runs generally require substantially more memory and time than the CPU smoke path.

## Local verification

Run the pure-logic test suite first:

```bash
python -m unittest tests/test_mixed_breed_benchmark.py
```

Then run a real, fixed-prefix smoke check on a small number of external images:

```bash
python src/run_mixed_breed_benchmark.py \
  --experiment imagenet \
  --mode smoke \
  --device cpu \
  --max-samples 8
```

Smoke mode writes to `results/mixed_breed_benchmark/smoke/<experiment>/`, which is ignored by Git. It confirms data loading, real preprocessing, model execution, ranking, metrics, and result writing. It is not a reportable result. The configuration has a small `smoke_models` subset for ImageNet, VLM, and fusion runs; full mode uses the complete model list. A first weight download may dominate the elapsed time.

Use the same command shape for `vlm`, `fusion`, `qwen`, or `finetune`. The fine-tuning smoke path performs only the configured small number of optimizer steps.

## Full runs

Run a complete experiment explicitly:

```bash
python src/run_mixed_breed_benchmark.py \
  --experiment imagenet \
  --mode full \
  --device auto
```

Every full run writes a timestamped directory under `results/mixed_breed_benchmark/` containing `run.md`, `metrics.json`, and `predictions.csv`. Review all three files before committing evidence. The metrics file records the actual sample count and class order; the prediction file permits metrics to be recomputed row by row.

## Analysis and figures

Generate summaries only from a saved run:

```bash
python scripts/analyze_mixed_breed_benchmark.py \
  results/mixed_breed_benchmark/<run-id>
```

The script does not contain fallback benchmark values. It writes a method comparison, per-combination summary, and `source.json` under `docs/figures/mixed_breed_benchmark/`. Commit figures only after confirming that their source run is a reviewed full run.

## Relationship to the original exploratory run

The conversion removes interactive session state, shell-only setup commands, localized runtime text, decorative symbols, hard-coded sample counts, and fallback chart values. Model-specific preprocessing remains explicit. All experiment results are calculated from the resolved sample list and saved predictions.

Exact agreement with the exploratory run can be established only for outputs that retained sample-level predictions or model scores. Summary-only values can be checked at the aggregate level but do not prove sample-level equivalence. Differences caused by a model revision, preprocessing revision, missing source image, or hardware-sensitive floating-point ranking must be reported rather than silently replaced with an earlier value.

The benchmark is exploratory because vocabulary choices, prompts, fusion weights, and residual strengths were examined on the same external collection. Do not describe these comparisons as an independently selected final test result.
