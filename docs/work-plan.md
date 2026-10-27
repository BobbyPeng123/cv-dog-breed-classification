# Work Plan

All tasks below are proposed from the midterm draft. Owners and dates must be agreed by the team. No experiment is marked complete.

| ID | Task | Owner | Target date | Status | Expected evidence |
| --- | --- | --- | --- | --- | --- |
| T1 | Add members, attach original proposal, agree scope and discussion time | [Unassigned] | [To agree] | Open | Team table, proposal, discussion decisions |
| T2 | Obtain data, agree breed subset, freeze partitions and preprocessing | [Unassigned] | [To agree] | Open | Source, counts, breed list, split manifests, config, real preprocessing sample |
| T3 | Implement and evaluate HOG + linear SVM | [Unassigned] | [To agree] | Open; depends on T2 | Reproducible command, config, metrics, predictions, run record |
| T4 | Implement and evaluate pretrained features + classifier | [Unassigned] | [To agree] | Open; depends on T2 | Model and weights identity, command, config, metrics, predictions, run record |
| T5 | Compare methods and inspect visually similar breeds | [Unassigned] | [To agree] | Open; depends on T3 and T4 | Same-test-set comparison, confusion matrices, supported findings |
| T6 | Complete report, figures, references, and consistency review | [Unassigned] | [To agree] | Open | Evidence-linked report with resolved placeholders |
| T7 | Decide whether partial fine-tuning fits the schedule | [Unassigned] | [To agree] | Optional; undecided | Recorded go/no-go decision and rationale |

When work begins, create a task issue and add its link here. An owner can be assigned after they accept the repository invitation. Keep this table aligned with issues and the report.

## Decisions to agree

- Breed subset and justification for visually similar breed groups.
- Dataset acquisition source, any filtering, and image identity convention.
- Train/validation/test partition policy, seed, and immutable split identifiers.
- Input resolution and preprocessing for each method.
- Pretrained model, weights, feature layer, and downstream classifier.
- Metric implementation, class ordering, top-3 ranking and tie handling.
- Compute availability, due dates, and whether to attempt fine-tuning.

Record agreed decisions and their rationale in [discussion notes](discussions.md).
