# BrainAge-Demo

Predict the **brain age** of a person from a raw T1-weighted MRI. One command goes from a NIfTI file to an age
in years, in two to four minutes on an ordinary computer (no GPU).

```
$ brainage predict sub-01_T1w.nii.gz --age 63
sub-01_T1w.nii.gz    66.41 years  gap=+3.41
```

This repository is associated with a paper currently under review. It is **not a medical device**: the
result is for research and must not be used for diagnosis.

## Quick start

Python 3.10 or later, Linux or macOS (Docker: see [below](#docker)).

**1. Install**

```bash
python -m venv brainage-env && source brainage-env/bin/activate
pip install "brainage[cpu] @ git+https://github.com/tetra-tools/BrainAge-Demo"
```

**2. Download the model** (17 MB)

```bash
URL=https://github.com/tetra-tools/BrainAge-Demo/releases/download/model-sfcn-v1.0.0
mkdir -p models && cd models
curl -LO $URL/brainage-sfcn-1.0.0.tar.gz -LO $URL/brainage-sfcn-1.0.0.tar.gz.sha256
sha256sum -c brainage-sfcn-1.0.0.tar.gz.sha256        # macOS: shasum -a 256 -c
tar -xzf brainage-sfcn-1.0.0.tar.gz && cd ..
export BRAINAGE_BUNDLE=$PWD/models/brainage-sfcn-1.0.0
brainage info                                         # prints "Checksums: OK"
```

**3. Predict**

```bash
brainage predict sub-01_T1w.nii.gz --age 63                 # one scan
brainage predict /path/to/bids -o brain_age.tsv             # every *_T1w.nii(.gz) of a folder
brainage predict --list subjects.tsv -o brain_age.tsv       # columns: path, and optionally age, subject_id
```

From Python:

```python
from brainage import BrainAgePipeline

pipe = BrainAgePipeline("models/brainage-sfcn-1.0.0")
result = pipe.predict("sub-01_T1w.nii.gz", chronological_age=63)
print(result.predicted_age, result.brain_age_gap)
```

## Which scans

| Needed | Not suitable |
|---|---|
| 3D T1-weighted image, NIfTI (`.nii`, `.nii.gz`) | T2, FLAIR, diffusion, functional images |
| Whole head, any orientation and resolution | Skull-stripped images |
| Raw, as converted from the scanner | Images already normalised or segmented |

The program does not check the contrast: a T2 image named as a T1w gets an age too.

## Reading the result

* **`predicted_age`**: the age the model estimates from the image, in years.
* **`brain_age_gap`**: predicted age minus chronological age. Positive: the brain looks older than the person's age.
  The chronological age is first rounded down to whole years (63.9 → 63), as the model was trained that way.
* A gap of a few years in one person is within the error of the model. The gap is meant for comparing groups.
* Predictions are pulled towards the mean age: too high in young people, too low in old ones. Compare groups of
  the same age, or adjust for age.
* Check the registration of a few scans with `--save-preprocessed qc/`, above all when an age looks surprising.

More in [docs/USAGE.md](docs/USAGE.md#reading-the-results).

## Docker

```bash
docker build -t brainage:0.2.1 .
docker run --rm \
  -v "$PWD/models/brainage-sfcn-1.0.0:/opt/brainage/model:ro" \
  -v /path/to/scans:/data:ro -v "$PWD/results:/out" \
  brainage:0.2.1 predict /data -o /out/brain_age.tsv
```

## How it works

```
raw T1w → N4 bias correction → rigid + affine registration to avg152T1 (1 mm) → intensity normalisation
        → brain mask → crop to 160×192×160 → SFCN network (ONNX) → age in years
```

These steps repeat the preparation of the training images. The network is the SFCN of
[Peng et al., 2021](https://doi.org/10.1016/j.media.2020.101871), trained on healthy participants.

## Documentation

| Page | Content |
|---|---|
| [docs/USAGE.md](docs/USAGE.md) | Every option of the command line, Docker and Python; results; errors and solutions |
| [docs/PREPROCESSING.md](docs/PREPROCESSING.md) | Each preprocessing step and its equivalence with training |
| [docs/MODEL_FORMAT.md](docs/MODEL_FORMAT.md) | What the model bundle holds; making and publishing a new one |
| [CHANGELOG.md](CHANGELOG.md) | Versions |

The training code, and the analyses behind the figures and results of the paper, are kept in a separate research
repository (`jycampion/SFCN-T1w`, private while the paper is under review).

## Development

```bash
git clone https://github.com/tetra-tools/BrainAge-Demo && cd BrainAge-Demo
pip install -e ".[cpu,dev]"
pytest -m "not slow"      # bundle, ONNX parity, preprocessing identical to training
pytest                    # also N4 and registration on a synthetic raw scan
```

The tests make their own images and model: no data needed. License: [MIT](LICENSE).
