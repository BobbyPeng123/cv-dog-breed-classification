# Contributing

## First contribution

1. Accept the repository invitation and read the [midterm draft](docs/midterm-report.md).
2. Add your name and GitHub username to [TEAM.md](TEAM.md).
3. Claim a task in the [work plan](docs/work-plan.md), or open an issue using a task template.
4. Submit a focused pull request and ask a teammate to review it.

The report and shared documentation use English. Discussion can use whichever language the team prefers.

## Edit directly on GitHub

Open the target file, click the edit button, and make your changes. When saving, select a new branch and create a pull request. Use the PR description to explain what changed and link any supporting files. Review the rendered Markdown before submitting.

## Work locally

Clone using the URL shown under the repository's **Code** button. Then, from the cloned folder:

```bash
git switch main
git pull --ff-only
git switch -c docs/update-dataset-progress
# Edit the relevant files.
git diff
git add docs/midterm-report.md
git commit -m "Document verified dataset preparation progress"
git push -u origin docs/update-dataset-progress
```

Open a pull request from your branch into `main`. Use a descriptive branch name such as `data/freeze-splits`, `baseline/hog-svm`, or `features/pretrained-comparison` for other work. Review before merging is a team convention; it is not enforced by repository rules in this initial setup.

## Report edits

- Replace placeholders only with confirmed information; otherwise keep the placeholder and explain the open question.
- Separate planned work from completed work.
- Link numerical results to an actual run record and supporting metrics or predictions.
- Preserve another contributor's work when resolving a conflict.
- For figures, record the image source, preprocessing, model, true label, predictions, and sample count as applicable.
- Verify citation details and add the original proposal before final submission.

## Experiments

Agree on a breed subset and fixed train/validation/test partitions before comparing methods. Fit data-dependent preprocessing and classifiers on training data; use validation data for choices and reserve test data for the agreed evaluation. Record any model-specific preprocessing differences.

Each reported run should include the code revision, environment, settings, split identifier, seed, class mapping, evaluated sample count, and artifact locations. Copy [results/run-template.md](results/run-template.md) for each run. Use one consistent definition of accuracy, macro-F1, and top-3 accuracy across methods, and document any deviation.

Keep small reviewable evidence in Git. Keep raw images, checkpoints, feature arrays, and large outputs in an agreed storage location, with access instructions documented for the team. Check `git diff --cached` before committing.
