# Data

Planned candidate: Stanford Dogs, as stated in the supplied proposal summary. Acquisition and preprocessing are not confirmed.

Keep raw images and processed datasets local under `data/raw/` and `data/processed/`; these directories are ignored by Git. Document the source, download procedure, usage terms, and exact dataset version before use.

Before training, add a reviewed breed list and small split manifests under `data/splits/`. Use relative image identifiers, class labels, and partition names rather than machine-specific absolute paths. Both methods must use the same manifests. Record per-class counts, the split policy, seed, duplicate handling, and identifiers or hashes that allow another teammate to verify the partition.

No dataset or split manifest is included in this initial repository.
