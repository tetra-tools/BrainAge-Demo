# User guide

* [Command line](#command-line)
* [Docker, Singularity and Apptainer](#docker-singularity-and-apptainer)
* [Python](#python)
* [Reading the results](#reading-the-results)
* [Speed and reproducibility](#speed-and-reproducibility)
* [Errors and solutions](#errors-and-solutions)

## Command line

```
brainage predict [INPUTS ...] [--list FILE] [--pattern GLOB] [--age AGE] [--bundle DIR] [-o FILE] [--json]
                 [--save-preprocessed DIR] [--skip-bias-correction] [--skip-registration]
                 [--threads N] [--cpu | --providers P ...] [--no-verify] [--fail-fast]
brainage info    [--bundle DIR]
brainage export  --checkpoint CKPT --landmarks NPY --template NII --mask NII --version V --out DIR [--archive]
brainage archive BUNDLE_DIR [-o FILE]
```

`-v` (debug) and `-q` (errors only) go before the command: `brainage -q predict ...`.

### What to predict

| Option | Meaning |
|---|---|
| `INPUTS` | NIfTI files and/or folders. A folder is searched with its subfolders, except `derivatives/` |
| `--pattern` | File names taken from a folder. Default `*_T1w.nii*` (BIDS names); `'*'` takes every NIfTI file. Files given by name are always taken |
| `--list` | Table with a `path` column and optional `age` and `subject_id`. Tabs in `.tsv` and `.txt`, commas or semicolons in `.csv` (as saved by Excel). Relative paths start from the folder of the table |
| `--age` | Chronological age, for a single image |
| `--bundle` | Model folder. Default: `$BRAINAGE_BUNDLE`, then `/opt/brainage/model` |

A list with ages:

```
path	age	subject_id
sub-01/anat/sub-01_T1w.nii.gz	63.9	sub-01
sub-02/anat/sub-02_T1w.nii.gz		sub-02
```

An empty age gives a prediction without a gap. An age that is not a number, infinite or negative stops the command
and names the line.

### What to write

| Option | Meaning |
|---|---|
| `-o`, `--output` | `.tsv` or `.csv` (one row per image) or `.json` (also the time of each step and the files saved). Written after each image: an interrupted batch keeps its results |
| `--json` | Prints the full results on the screen |
| `--save-preprocessed DIR` | Two images per scan to check: `<name>_space-template_desc-biascorr_T1w.nii.gz` (after registration) and `<name>_desc-modelinput_T1w.nii.gz` (what the network receives). `<name>` is the `subject_id`, else the file name; scans with the same name get their folder in front |

### How to run

| Option | Meaning |
|---|---|
| `--skip-bias-correction` | The image already had an N4 correction |
| `--skip-registration` | The image is already on the template grid (157 × 189 × 156, avg152T1 1 mm); any other grid is refused |
| `--threads N` | CPU threads. `1` gives exactly the same result at each run |
| `--cpu`, `--providers` | Force the CPU, or choose the ONNX Runtime providers |
| `--fail-fast` | Stop at the first image that fails. The results so far, the failed image included, are still written |
| `--no-verify` | Do not check the checksums of the model (faster start) |

## Docker, Singularity and Apptainer

```bash
docker build -t brainage:0.2.1 .

# model mounted at run time: inputs in /data, results in /out
docker run --rm \
  -v "$PWD/models/brainage-sfcn-1.0.0:/opt/brainage/model:ro" \
  -v /path/to/scans:/data:ro -v "$PWD/results:/out" \
  brainage:0.2.1 predict /data --threads 8 -o /out/brain_age.tsv

# or model inside the image
docker build -t brainage:0.2.1-sfcn1.0.0 --target bundled --build-arg BUNDLE_DIR=models/brainage-sfcn-1.0.0 .
docker run --rm -v /path/to/scans:/data:ro brainage:0.2.1-sfcn1.0.0 predict /data/sub-01_T1w.nii.gz
```

* The container runs as user 1000. If `/out` is not writable, add `-u $(id -u):$(id -g)`.
* On a cluster: `apptainer build brainage.sif docker-daemon://brainage:0.2.1`, then
  `apptainer run -B models/brainage-sfcn-1.0.0:/opt/brainage/model brainage.sif predict ...`.
* Behind a proxy without access to `download.pytorch.org`: `--build-arg TORCH_INDEX_URL=https://pypi.org/simple`
  (larger download, same behaviour).

## Python

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu     # optional: smaller, CPU-only PyTorch
pip install "brainage[cpu] @ git+https://github.com/tetra-tools/BrainAge-Demo"
```

With an NVIDIA GPU, use `brainage[gpu]` **instead of** `brainage[cpu]` (the two overwrite each other). Only the
network runs on the GPU, a few seconds at most: the preprocessing stays on the CPU.

```python
from brainage import BrainAgePipeline

pipe = BrainAgePipeline("models/brainage-sfcn-1.0.0", num_threads=8)      # load once

res = pipe.predict("sub-01_T1w.nii.gz", chronological_age=63.9, subject_id="sub-01")
res.chronological_age, res.predicted_age, res.brain_age_gap               # e.g. 63.0, 66.41, 3.41
res.timings                                                               # seconds per step
res.to_dict()                                                             # ready for JSON

# several scans: one that fails does not stop the others (status "error" and its message)
results = pipe.predict_many(["a.nii.gz", "b.nii.gz"], chronological_ages=[70, None])
# on_result: a function called with each result as soon as it is ready
pipe.predict_many(paths, on_result=lambda r: print(r.input_path, r.predicted_age))

# images already corrected and registered
pipe.predict("sub-01_space-avg152T1_desc-biascorr_T1w.nii.gz", skip_bias_correction=True, skip_registration=True)

# separate steps
tensor = pipe.preprocessor.run("sub-01_T1w.nii.gz").tensor                # (1, 1, 160, 192, 160), float32
age = pipe.predictor.predict(tensor)                                      # array of ages
```

`predict` raises an exception on failure; `predict_many` does so only with `fail_fast=True`. Set `num_threads`
before ANTs is first used in the process: its thread count is fixed at first use.

## Reading the results

| Column | Meaning |
|---|---|
| `subject_id` | From `--list` or the Python call |
| `input_path` | The image |
| `predicted_age` | Age estimated by the model, in years, not rounded |
| `chronological_age` | Age given, **rounded down to whole years** |
| `brain_age_gap` | `predicted_age` − `chronological_age` |
| `status`, `error` | `ok`, or `error` with its message |
| `model_name`, `model_version` | Model used, to report with the results |
| `total_seconds` | Time for this image |

**Why the age is rounded down.** The model was trained on ages rounded down to whole years, so it estimates that
age. With a decimal age, the gap would be shifted by half a year on average.

**One person.** The gap mixes the state of the brain, the scanner and the error of the model. It cannot say that
one person is ill or healthy.

**Groups.** Like every age regression, the model pulls predictions towards the mean age of its training set: the gap
decreases with age even in healthy people. Compare groups of the same age and sex, or put age and sex in the statistical
model. Scanner and site also shift the gap: compare within a site, or adjust for it.

**Participants scanned several times.** Use the same scanner and sequence if possible, and `--threads 1` to
remove the small variation of the registration.

**Outside the training conditions.** Large lesions, previous surgery, strong motion, contrast agent or an unusual
sequence can give an age without an error. Look at the saved images before using it.

## Speed and reproducibility

A raw scan takes about two to four minutes with 4 threads, nearly all of it for N4 and the registration. Images are processed one after
the other: to go faster on a cluster, split the list and run several jobs.

The registration always uses the same random seed. With `--threads 1` the result is identical at each run (the
registration is about 2.5 times slower); with more threads the registered image changes slightly between runs.

## Errors and solutions

| Message | What to do |
|---|---|
| `No manifest.json in '...'` | Give the unpacked model folder with `--bundle` or `BRAINAGE_BUNDLE`, not the `.tar.gz` |
| `Checksum mismatch` | The model was modified or not fully downloaded: download it again |
| `No NIfTI file named like '*_T1w.nii*'` | Your files have other names: `--pattern '*t1*.nii.gz'`, for example |
| `expected a 3D T1w volume` | The file has several volumes (functional or diffusion series), or is not a T1w |
| `image grid ... does not match the template/mask grid` | The image is not on the template grid: remove `--skip-registration` |
| `--list file must have a 'path' column` | Check the header, and the separator: tabs in `.tsv`, commas or semicolons in `.csv` |
| `--age can only be used with a single input` | Put the ages in a `--list` table |
| Surprising age, no error | Run again with `--save-preprocessed qc/` and compare the registered image with `template.nii` of the model folder |

Exit codes: `0` every image predicted; `1` at least one image failed; `2` nothing could start (model not found or
damaged, wrong option or list).
