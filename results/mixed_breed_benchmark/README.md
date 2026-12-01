# Mixed-Breed Benchmark Results

Each completed full run belongs in its own directory and contains:

- `run.md` with the command, code revision, environment, hardware, data source, and limitations;
- `metrics.json` with the effective settings, sample count, class order, and metrics;
- `predictions.csv` with sample identifiers, source category labels, rankings, and per-sample metric flags.

The ignored `smoke/` directory is reserved for local execution checks. Raw images, model weights, and feature caches are not committed.

## Imported exploratory evidence

`exploratory-export-399/` preserves the reviewed 399-sample result export that
predates the repository runner. Its metadata distinguishes imported aggregate
tables from metrics that can be recomputed from sample-level predictions. It
must not be presented as a reproduced runner result.
