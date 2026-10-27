# Dog Breed Classification — Midterm Report

**[Working Draft]**

To teammates: here is a structure, where bracketed fields are tentative placeholders to be answered or changed. Please propose a time, including your time zone, for the next discussion about content in [discussion notes](discussions.md) or an issue.

*Any bracketed placeholder herein is an envisaged direction and does not represent a finding; it may need to be considered, deleted, or developed further.*

Members:

- [Name and number]
- [Name and number]
- [Name and number]
- [Name and number]

## 1. Research Goal and Scope

We seek to explore image-based dog breed classification, particularly the distinction between visually similar breeds.

In the previous proposal, we considered several likely breed candidates instead of one category, including for dogs with mixed ancestry. Visual classifications do not establish genetic ancestry or an individual dog's temperament. The core technical question is whether pretrained visual features provide better classification performance than a classical Histogram of Oriented Gradients (HOG) baseline on a consistent test set.

Research documents the limits of identifying breed heritage from appearance (Gunter et al., 2018). HOG provides a classical gradient descriptor (Dalal & Triggs, 2005), while fine-grained image classification research motivates evaluation of deep visual features (Xie et al., 2015).

## 2. Planned Data, Methods, and Evaluation

The previous proposal identifies Stanford Dogs as the principal candidate dataset, comprising 20,580 images across 120 breeds. We proposed selecting a manageable breed subset and resizing images to a consistent resolution. A HOG descriptor followed by a linear Support Vector Machine (SVM) is the baseline. The comparison pipeline extracts pretrained visual features and trains a lightweight classifier. Partial fine-tuning is an optional extension dependent on schedule and computing resources.

The planned comparison maintains consistent breed subsets and data partitions between methods. Performance will be evaluated with classification accuracy, macro-F1, top-3 accuracy, and confusion matrices. Particular attention will be allocated to visually similar breeds and cases in which the correct category appears among high-ranked predictions without being ranked first. These are planned procedures, not confirmed completed experiments.

## 3. Progress Since the Proposal

### 3.1 Dataset and preprocessing

[Dataset obtained, selected breeds, image count, training/validation/test partition, preprocessing completed, person responsible, and supporting file locations.]

### 3.2 HOG and linear SVM baseline

[Implementation and training status. For example: HOG parameters, SVM configuration, testing procedure, numerical results, and file locations.]

### 3.3 Pretrained-feature comparison

[Pretrained model, feature extraction and classifier status, training or evaluation results, and supporting code or logs. Confirm whether fine-tuning will be attempted.]

## 4. Intermediate Results and Evidence

| Approach | Status | Accuracy | Macro-F1 | Top-3 accuracy |
| --- | --- | --- | --- | --- |
| HOG + linear SVM | [Pending] | [Pending] | [Pending] | [Pending] |
| Pretrained features + classifier | [Pending] | [Pending] | [Pending] | [Pending] |

[Add a fine-tuned model row only if this extension is undertaken.]

[Figure 1: a verified sample of actual image preprocessing.]

[Caption: input, transformation, and source of the image.]

[Figure 2: a verified classification example or confusion matrix.]

[Caption: model, actual label, and predictions or matrix interpretation.]

[Explain one or two actual findings, such as a classification difference or recurring confusion pattern. Indicate the sample size and supporting result files.]

## 5. Changes to Timeline, Scope, or Methods

[Whether the timetable or technical scope changed from the previous proposal.]

## 6. Next Steps

[Foreseeable tasks; agreed owners; timeline; expected evidence or deliverables. See the shared work plan for proposed tasks.]

## 7. Interim Summary

[A summary of confirmed accomplishments, the most informative intermediate result, and the next verified milestone.]

## References

[References in the previous proposal.]

[Extra references.]

[Reference to the proposal itself, cited in Sections 1 and 2 above.]

Citation completion is tracked in [references.md](references.md). The supplied author-year citations and dataset description are retained from the draft; their source details still need to be checked before submission.
