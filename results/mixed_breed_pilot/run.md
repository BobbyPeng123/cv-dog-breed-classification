# Mixed-breed Top-2 pilot

The experiment design, external data source, download instructions, and verification procedure are documented in [`docs/mixed-breed-top2-pilot.md`](../../docs/mixed-breed-top2-pilot.md).

## Purpose

This exploratory evaluation compares whether the ten-breed MobileNetV2, ResNet18, and EfficientNet-B0 feature classifiers place two externally assigned breed labels among their highest-scoring classes. It does not evaluate genetic ancestry.

## Data and eligibility

The external `luciaharley/pytorch-dog-classifier` dataset contains 400 Google Images assigned to 20 two-breed combinations. Its annotations are search-derived labels; the repository does not provide DNA, pedigree, owner confirmation, or per-image source records.

The ten-breed classifier can score an image only against its ten fitted classes. We therefore included a combination only when both assigned labels occur in those classes. This produced 60 images from three combinations:

- German Shepherd + Labrador Retriever
- Golden Retriever + Labrador Retriever
- Malamute + Golden Retriever

The external images were used only for evaluation. They were not added to training or validation, and the fixed project split was unchanged.

## Method

`src/evaluate_mixed_breed_pilot.py` follows the main ablation protocol. It extracts frozen MobileNetV2, ResNet18, and EfficientNet-B0 features with the shared MobileNetV2 input transform, selects `C` on the original validation partition, and fits each final SVM on training plus validation. For each external image, it ranks the ten classifier scores and checks whether the two assigned labels occur in the Top-2 and Top-3 predictions.

## Results

| Backbone | Both labels in Top-2 | At least one in Top-2 | Both labels in Top-3 | At least one in Top-3 |
| --- | ---: | ---: | ---: | ---: |
| MobileNetV2 | 45.0% | 86.7% | 56.7% | 95.0% |
| ResNet18 | 56.7% | 95.0% | 73.3% | 100.0% |
| EfficientNet-B0 | 41.7% | 96.7% | 65.0% | 98.3% |

## Interpretation

This pilot measures agreement with the external dataset's two-breed annotations. ResNet18 achieved the highest both-label Top-2 and Top-3 rates, while EfficientNet-B0 achieved the highest at-least-one-label Top-2 rate. Because the labels are not ancestry-verified and the subset contains only three combinations, the pilot supports a limited image-label comparison rather than a claim about biological parentage.

Detailed outputs are in `metrics.json` and `predictions.csv`. The downloaded images remain outside the repository.
