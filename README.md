# Dog Breed Classification — CV Project

Team workspace for a computer vision project comparing **HOG + linear SVM** with **pretrained visual features + a lightweight classifier**, with particular attention to visually similar dog breeds.

**Current status: experiments and report drafting.** The repository contains the team's [ten-breed comparison](docs/ten-breed-comparison.md), separate [four-retriever experiments](experiments/four_retrievers/README.md), a [frozen-backbone/pretraining ablation](docs/backbone-ablation.md), and an [exploratory mixed-breed Top-2 pilot](docs/mixed-breed-top2-pilot.md). These studies use different evaluation protocols; read their evidence and limitations before comparing numbers. Bracketed fields in the midterm draft remain tentative placeholders, not findings.

## Start here

- [Midterm report](docs/midterm-report.md) — the shared English working draft.
- [Work plan](docs/work-plan.md) — tasks, owners, status, and expected evidence.
- [Team](TEAM.md) — names and GitHub handles to fill in.
- [Discussion notes](docs/discussions.md) — availability, agenda, and decisions.
- [References](docs/references.md) — citations to verify and the original proposal to attach.
- [Contribution guide](CONTRIBUTING.md) — browser edits and Git workflow.
- [Backbone ablation](docs/backbone-ablation.md) — MobileNetV2, ResNet18, EfficientNet-B0, and random frozen controls, including the discovered duplicate-image audit.
- [Mixed-breed Top-2 pilot](docs/mixed-breed-top2-pilot.md) — external data source, eligibility rule, results, and reproduction steps.
- [Mixed-breed benchmark](docs/mixed-breed-benchmark.md) — expanded ImageNet, VLM, fusion, Qwen, and fine-tuning experiments with local smoke verification.

**To teammates:** Here is a starting structure. Bracketed fields are tentative and may be answered, changed, removed, or deferred. Please propose a time, with your time zone, for the next content discussion in an issue or in [discussion notes](docs/discussions.md).

## Comparison status

| Item | Plan | Status |
| --- | --- | --- |
| Dataset | Separate fixed Stanford Dogs ten-breed and four-retriever subsets | Manifests and evidence available |
| Baseline | HOG descriptors + linear SVM | Results available in the study guides |
| Comparison | Frozen pretrained features + linear SVM; backbone and random-feature controls | Results available in the study guides |
| Optional extension | Partial fine-tuning, if time and compute allow | Undecided |
| Evaluation | Accuracy, macro-F1, top-3 accuracy, confusion matrices | Study-specific evidence available; distinguish test from validation |

Use the same selected breeds and saved train/validation/test partitions for both methods. Record preprocessing and model settings in `configs/` and link every reported result to its supporting files. Image-based predictions do not establish genetic ancestry or an individual dog's temperament.

## Repository layout

```text
docs/                 Midterm report, work plan, discussions, references
data/                 Data acquisition and split documentation; images stay local
configs/              Shared experiment settings (implementation pending)
src/                  Reusable implementation (pending)
notebooks/            Exploratory analysis (pending)
results/              Small verified metrics, evidence, and run records
docs/figures/         Verified figures and captions for the report
.github/              Issue and pull request templates
```

## Contributing

After accepting a collaborator invitation, open a file on GitHub, choose **Edit**, make a small change, and propose it on a new branch through a pull request. Another teammate can review it before merging. For local work, see [CONTRIBUTING.md](CONTRIBUTING.md).

Start by filling in your row in `TEAM.md` and claiming a task in `docs/work-plan.md` through a pull request. Use Issues for questions and task tracking; include a link to the relevant report section or evidence.

For runnable commands and dependencies, see the [ten-breed reproduction guide](docs/ten-breed-comparison.md), [four-retriever reproduction guide](experiments/four_retrievers/README.md), [backbone ablation guide](docs/backbone-ablation.md), [mixed-breed pilot guide](docs/mixed-breed-top2-pilot.md), and [expanded mixed-breed benchmark guide](docs/mixed-breed-benchmark.md). The shared midterm report still needs the team's reviewed findings and member information.

## Evidence and shared files

- Keep unresolved items marked `[Pending]` or `[To confirm]`.
- Add metrics only after a real run; record the code revision, settings, split, sample count, and artifact locations using [the run template](results/run-template.md).
- Keep raw datasets, feature caches, model weights, and credentials out of Git. The `.gitignore` covers common generated files; review the staged files before committing.
- Review dataset terms before sharing images. Store only permitted report figures with their source and transformation documented.

## Repository access

This project is intended to start as a private team repository. The owner can invite teammates through **Settings → Collaborators → Add people** once GitHub usernames are available. Access begins after each person accepts the invitation. A repository link alone does not grant access.
