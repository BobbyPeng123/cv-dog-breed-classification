# Results and Evidence

No experimental results are included yet. `metrics-template.csv` is a schema/example of pending work, not an evaluation output. Empty numeric fields mean unavailable, never zero.

For each real run, create `results/<run-id>/` containing a completed copy of [run-template.md](run-template.md), small metrics files, and reviewable evidence. Record the exact training code revision and configuration; the evidence commit can be made afterward. Store large artifacts outside Git and document their location and access requirements.

Recommended metric fields are shown in [metrics-template.csv](metrics-template.csv). Report accuracy, macro-F1, and top-3 accuracy as fractions from 0 to 1 in saved files; state explicitly if a report displays percentages. Include evaluated sample count and split identifier. Record class order and metric definitions in the run record.

For comparison, check that the same sample identifiers and labels were evaluated for both methods. Do not fill the midterm results table from illustrative values or unverified logs.
