# Trained model: format and storage

## TL;DR

| What | Format | Where |
|---|---|---|
| **Production model** | **Model bundle** = `model.onnx` + preprocessing assets + `manifest.json` (SHA-256), packed as `brainage-sfcn-<version>.tar.gz` | **GitHub Release** of `tetra-tools/BrainAge-Demo`, never committed to git. Version 1.0.0 is under the tag `model-sfcn-v1.0.0` (the same files stay under `test`, its first name) |
| Docker image | `runtime` (model mounted) and `bundled` (model inside) | Built locally from the `Dockerfile` |
| Training source of truth | Lightning `model_best_score.ckpt` (+ W&B run) | Research repository, not public. Its SHA-256 is written into the bundle manifest for traceability |

## Why ONNX (and not the `.ckpt` or a `state_dict`)

* **Self-describing graph**: the architecture is inside the file. A `.ckpt` needs the exact Python
  class (`models/sfcn.py`), PyTorch Lightning, and is a pickle (arbitrary code execution on load).
* **Small runtime**: `onnxruntime` (CPU or CUDA), no Lightning; the image only keeps torch because
  TorchIO needs it for the preprocessing.
* **Frozen inference behaviour**: BatchNorm in eval mode and Dropout removed are baked into the graph;
  nobody can forget `model.eval()`.
* **Verified at export**: `brainage export` compares PyTorch and ONNX Runtime outputs and refuses to
  write the bundle if they differ by more than 0.01 year (the diff is stored in the manifest).
* Exported in **float32**, dynamic batch axis, opset 18, single file (no external `.data`).

TorchScript or `torch.export` (`.pt2`) would also work but tie production to a PyTorch version;
safetensors only stores weights (code still needed). ONNX is the most portable choice here.

## Why a *bundle* and not just `model.onnx`

The network is only valid with the exact preprocessing it was trained with. Shipping the model alone
is how silent errors happen (wrong landmarks → shifted intensities → biased ages, no crash). The bundle
contains everything that defines the model's input distribution:

```
brainage-sfcn-1.0.0/
├── manifest.json      # version, architecture, preprocessing parameters, sha256 of every file
├── model.onnx         # SFCN (h32, MAE) – float32
├── t1_landmarks.npy   # cached_data/t1_landmarks.npy (HistogramStandardization, trained on IXI)
├── template.nii       # ravg152T1_1mm.nii (registration target)
└── brain_mask.nii     # ravg152T1_1mm_defaced.nii (> 0.1 at runtime)
```

Checksums are verified each time the bundle is loaded (`--no-verify` to skip), so a modified or
partially downloaded bundle is rejected.

## Creating a bundle

For the maintainers of the model, on the machine that holds the checkpoint:

```bash
pip install "brainage[cpu,export] @ git+https://github.com/tetra-tools/BrainAge-Demo"
brainage export \
  --checkpoint model_best_score.ckpt \
  --landmarks  t1_landmarks.npy \
  --template   ravg152T1_1mm.nii \
  --mask       ravg152T1_1mm_defaced.nii \
  --version 1.0.1 --notes "data, options and accuracy of this model" \
  --out dist/brainage-sfcn-1.0.1 --archive
```

The same command works in Docker: mount the folder of these files and `/out`, then
`docker run ... brainage:0.2.1 export ...`.

> The checkpoint must be the one whose training cache was built with **this** `t1_landmarks.npy`
> and **this** mask. If several `cached_data` folders exist, take the landmarks from the one used
> for that run.

## Publishing

```bash
gh release create model-sfcn-v1.0.1 -R tetra-tools/BrainAge-Demo \
  --title "SFCN brain-age model 1.0.1" --notes-file dist/brainage-sfcn-1.0.1/manifest.json \
  dist/brainage-sfcn-1.0.1.tar.gz dist/brainage-sfcn-1.0.1.tar.gz.sha256
```

Then change the address in the quick start of `README.md`. **This repository is public, so a release is public at
once**: first check that the terms of the training datasets allow sharing the weights, and keep the copyright notice of the
MNI/avg152T1 template. The manifest is public too, notes included.

GitHub Releases keep versioned files up to 2 GB with the code, without Git LFS. The code does not depend on
where the bundle comes from. When the paper is published, archive the same `.tar.gz` on Zenodo to get a DOI.

## Versioning

* Bundle `version` = model version (SemVer): MAJOR when inputs/preprocessing change (new template,
  landmarks, registration), MINOR for a retrained model with the same preprocessing, PATCH for
  metadata-only fixes.
* Image tags: `brainage:<code-version>` (no model) and `brainage:<code-version>-sfcn<model-version>`.
* `manifest.format_version` is the bundle layout version understood by the library (currently 1).
