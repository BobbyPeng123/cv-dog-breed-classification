# Mixed-Breed Top-2 Pilot

## Purpose and scope

This pilot tests the mixed-breed Top-2 idea from the proposal with the existing ten-breed MobileNetV2 feature classifier. For each image, the experiment asks whether the two labels supplied by an external dataset appear among the classifier's two or three highest-scoring classes.

The experiment measures agreement with image annotations. The external repository describes its data as a hand-curated Google Images collection and does not provide DNA results, pedigree records, owner confirmation, or per-image source records. Its two-breed annotations are therefore externally assigned labels rather than verified ancestry.

## External data source

The images and annotations come from:

- Repository: [`luciaharley/pytorch-dog-classifier`](https://github.com/luciaharley/pytorch-dog-classifier)
- Dataset description: [repository README](https://github.com/luciaharley/pytorch-dog-classifier#datasets)
- Annotations: [`mixed_breeds.csv`](https://github.com/luciaharley/pytorch-dog-classifier/blob/main/mixed_breeds.csv)
- Images: [`mixed_breeds.zip`](https://github.com/luciaharley/pytorch-dog-classifier/blob/main/mixed_breeds.zip)
- Source revision used for this run: `ceab423a7d9a4049da2a2f42548df639c395a2c5`

At that revision, the dataset contains 400 images assigned to 20 two-breed combinations, with 20 images per combination. The downloaded files used for this run had these SHA-256 values:

```text
mixed_breeds.csv  e297188fdb4e332235f6c3b55df1b6867f99bce42b7a821b19a8347a08cb7624
mixed_breeds.zip  0ad3a9d6ae3b8dd91e2f1ac31ecd963b427649f2970571fde957f191c8050c7d
```

The external repository does not state a dataset license or provide per-image licensing information. Keep the downloaded images local and review their terms before redistributing them.

## Experimental design

The fitted classifier predicts only the ten classes in the main comparison. A mixed-breed image is eligible only when both external labels occur in those ten classes. This rule prevents the evaluation from treating a missing output class as a model error.

The eligibility filter selects 60 images from three combinations:

- German Shepherd + Labrador Retriever
- Golden Retriever + Labrador Retriever
- Malamute + Golden Retriever

The pilot uses the saved MobileNetV2 `IMAGENET1K_V2` feature extractor and the `StandardScaler` plus `LinearSVC` fitted on the original ten-breed training and validation images. The 60 external images are evaluation inputs only. They do not change `data/splits.csv`, model selection, or fitting.

For each image, the script ranks the decision scores for all ten classes and records four measures:

- both assigned labels in Top-2;
- at least one assigned label in Top-2;
- both assigned labels in Top-3;
- at least one assigned label in Top-3.

## Results

| Measure | Count | Rate |
| --- | ---: | ---: |
| Both labels in Top-2 | 27 / 60 | 45.0% |
| At least one label in Top-2 | 52 / 60 | 86.7% |
| Both labels in Top-3 | 34 / 60 | 56.7% |
| At least one label in Top-3 | 57 / 60 | 95.0% |

The both-label Top-2 rates were 50% for German Shepherd + Labrador Retriever, 65% for Golden Retriever + Labrador Retriever, and 20% for Malamute + Golden Retriever.

The results show that the classifier often ranks at least one assigned label highly, while placing both labels in Top-2 is more difficult. The evidence supports this image-label agreement statement for the selected 60 images. It does not support a conclusion about biological parentage.

## Download and reproduction

First reproduce the MobileNetV2 ten-breed model by following [`docs/ten-breed-comparison.md`](ten-breed-comparison.md). The following local file must exist before the pilot runs:

```text
results/mobilenet_v2_svm/model.joblib
```

The model file is intentionally ignored by Git, so a fresh clone must extract the Stanford Dogs features and run `src/train_pretrained_svm.py` before this experiment.

Download the external annotations and images into the ignored `data/external/` directory:

```bash
mkdir -p data/external/mixed_breed_pilot

curl -L \
  https://raw.githubusercontent.com/luciaharley/pytorch-dog-classifier/ceab423a7d9a4049da2a2f42548df639c395a2c5/mixed_breeds.csv \
  -o data/external/mixed_breed_pilot/mixed_breeds.csv

curl -L \
  https://raw.githubusercontent.com/luciaharley/pytorch-dog-classifier/ceab423a7d9a4049da2a2f42548df639c395a2c5/mixed_breeds.zip \
  -o data/external/mixed_breed_pilot/mixed_breeds.zip

unzip data/external/mixed_breed_pilot/mixed_breeds.zip \
  -d data/external/mixed_breed_pilot
```

Confirm the downloaded version and image count:

```bash
shasum -a 256 \
  data/external/mixed_breed_pilot/mixed_breeds.csv \
  data/external/mixed_breed_pilot/mixed_breeds.zip

find data/external/mixed_breed_pilot/mixed_breeds -type f | wc -l
```

The hashes should match the values above, and the file count should be `400`.

Run the pilot:

```bash
./.venv/bin/python src/evaluate_mixed_breed_pilot.py \
  --annotations data/external/mixed_breed_pilot/mixed_breeds.csv \
  --images data/external/mixed_breed_pilot \
  --model results/mobilenet_v2_svm/model.joblib \
  --output results/mixed_breed_pilot
```

## Result verification

The script prints the summary metrics and writes two evidence files:

- [`results/mixed_breed_pilot/metrics.json`](../results/mixed_breed_pilot/metrics.json) contains sample counts, eligible combinations, overall rates, and rates by combination.
- [`results/mixed_breed_pilot/predictions.csv`](../results/mixed_breed_pilot/predictions.csv) contains the two assigned labels, Top-1 through Top-3 predictions, and the four Boolean checks for every included image.

After rerunning, verify that `metrics.json` reports `source_rows: 400`, `compatible_rows: 60`, and the three combinations listed above. Compare the regenerated files with the committed evidence:

```bash
git diff -- \
  results/mixed_breed_pilot/metrics.json \
  results/mixed_breed_pilot/predictions.csv
```

An empty diff confirms that the regenerated results match the committed records. For a manual check, open `predictions.csv` and confirm that `both_in_top2` is true exactly when `top1` and `top2` contain both assigned labels, regardless of order.

## Files to review

- [`src/evaluate_mixed_breed_pilot.py`](../src/evaluate_mixed_breed_pilot.py): eligibility filtering, feature extraction, score ranking, and metric calculation.
- [`results/mixed_breed_pilot/run.md`](../results/mixed_breed_pilot/run.md): concise record of this completed run.
- [`results/mixed_breed_pilot/metrics.json`](../results/mixed_breed_pilot/metrics.json): machine-readable summary.
- [`results/mixed_breed_pilot/predictions.csv`](../results/mixed_breed_pilot/predictions.csv): sample-level evidence.

Raw images, the downloaded archive, cached features, and fitted model files remain local and are excluded by `.gitignore`.
