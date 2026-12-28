# Changelog

## 0.2.1

* The output file is written after each image: an interrupted batch keeps the results obtained so far. A file that cannot
  be written stops the command before the first image.
* `--list` reads the CSV files saved by Excel: "CSV UTF-8", and semicolons with ages such as `63,9` (refused before: "must
  have a 'path' column").

Predicted ages are the same as with 0.2.0, and model bundle 1.0.0 is unchanged.

## 0.2.0

* A folder given to `brainage predict` now takes only `*_T1w.nii` and `*_T1w.nii.gz`, outside `derivatives/`. Before,
  every NIfTI file was predicted, T2, FLAIR and masks included. `--pattern '*'` brings back every file.
* `--fail-fast` writes the results obtained before the error and returns `1` (before: nothing written, `2`).
* Python: `predict_many(on_result=...)` receives each result as soon as it is ready.
* `brainage export` reads checkpoints of models compiled with `torch.compile`.
* Documentation organised around use; the thesis analyses (`analysis/`) moved to the research repository.

Predicted ages are the same as with 0.1.0, and model bundle 1.0.0 is unchanged.

## 0.1.0

First version: library, command line, Docker image, model bundle.
