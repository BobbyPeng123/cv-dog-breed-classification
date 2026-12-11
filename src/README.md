# Implementation

The repository contains the HOG, pretrained-feature, backbone-ablation, mixed-breed pilot, and expanded mixed-breed benchmark implementations.

The expanded benchmark uses `run_mixed_breed_benchmark.py` as its command-line entry point and keeps reusable code in `mixed_breed_benchmark/`. See [`docs/mixed-breed-benchmark.md`](../docs/mixed-breed-benchmark.md) for its data layout, environment, smoke verification, complete runs, and evidence format.

Keep shared loading and metric definitions consistent within each study. Record model-specific preprocessing and do not compare results across different sample sets without stating the protocol difference.
