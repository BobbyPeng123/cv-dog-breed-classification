# Mixed-breed Top-2 pilot

The experiment design, external data source, download instructions, and verification procedure are documented in [`docs/mixed-breed-top2-pilot.md`](../../docs/mixed-breed-top2-pilot.md).

## Purpose

This exploratory evaluation tests whether the existing ten-breed MobileNetV2 + linear SVM classifier places two externally assigned breed labels among its highest-scoring classes. It does not evaluate genetic ancestry.

## Data and eligibility

The external `luciaharley/pytorch-dog-classifier` dataset contains 400 Google Images assigned to 20 two-breed combinations. Its annotations are search-derived labels; the repository does not provide DNA, pedigree, owner confirmation, or per-image source records.

The ten-breed classifier can score an image only against its ten fitted classes. We therefore included a combination only when both assigned labels occur in those classes. This produced 60 images from three combinations:

- German Shepherd + Labrador Retriever
- Golden Retriever + Labrador Retriever
- Malamute + Golden Retriever

The external images were used only for evaluation. They were not added to training or validation, and the fixed project split was unchanged.

## Method

`src/evaluate_mixed_breed_pilot.py` applies the same frozen MobileNetV2 ImageNet preprocessing and feature extractor used in the ten-breed experiment, then loads the saved linear SVM fitted on the original training and validation data. For each external image, it ranks the ten classifier scores and checks whether the two assigned labels occur in the Top-2 and Top-3 predictions.

## Results

Across 60 images:

- Both assigned labels appeared in Top-2 for 27/60 images (45.0%).
- At least one assigned label appeared in Top-2 for 52/60 images (86.7%).
- Both assigned labels appeared in Top-3 for 34/60 images (56.7%).
- At least one assigned label appeared in Top-3 for 57/60 images (95.0%).

The both-label Top-2 rate was 50% for German Shepherd + Labrador Retriever, 65% for Golden Retriever + Labrador Retriever, and 20% for Malamute + Golden Retriever.

## Interpretation

This pilot measures agreement with the external dataset's two-breed annotations. The results show that the classifier often ranks at least one assigned breed highly, while recovering both assigned labels is more difficult. Because the labels are not ancestry-verified and the subset contains only three combinations, the pilot supports a limited image-label comparison rather than a claim about biological parentage.

Detailed outputs are in `metrics.json` and `predictions.csv`. The downloaded images remain outside the repository.
