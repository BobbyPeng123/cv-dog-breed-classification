# Experiment Configuration

Add the agreed settings alongside the implementation. No choices below are finalized.

Record dataset and split identifiers, selected breeds, seed, input dimensions, preprocessing, HOG settings, SVM settings, pretrained architecture and weights, feature layer, classifier, and evaluation settings.

Prefer a shared data/split configuration and explicit method-specific settings. Record any deviation in the run notes. Do not put credentials or local absolute paths in committed configuration.

`mixed_breed_benchmark.json` is the single configuration for the expanded mixed-breed experiments. Command-line overrides are limited to experiment, mode, device, sample limit, and configuration path.
