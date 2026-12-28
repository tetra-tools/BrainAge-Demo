import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
import torch

from brainage import BrainAgePipeline, ModelBundle
from brainage.bundle import BundleError
from brainage.cli import main as cli
from brainage.inference import OnnxAgePredictor, TorchAgePredictor
from brainage.preprocessing import PreprocessingError, Preprocessor, clean_image_data


# --------------------------------------------------------------------- bundle
def test_bundle_manifest_and_checksums(bundle_dir):
    b = ModelBundle.load(bundle_dir)
    m = b.manifest
    assert m["model"]["channel_number"] == 8
    assert m["model"]["onnx_parity_max_abs_diff_years"] < 1e-2
    assert m["preprocessing"]["registration"] == "antsRegistrationSyNQuick.sh -t a"
    assert set(m["files"]) == {"model.onnx", "t1_landmarks.npy", "template.nii.gz", "brain_mask.nii"}
    assert cli(["info", "--bundle", str(bundle_dir)]) == 0


def test_tampered_bundle_is_rejected(bundle_dir, tmp_path):
    copy = tmp_path / "b"
    shutil.copytree(bundle_dir, copy)
    lm = np.load(copy / "t1_landmarks.npy")
    np.save(copy / "t1_landmarks.npy", lm + 1)
    with pytest.raises(BundleError, match="Checksum"):
        ModelBundle.load(copy)
    ModelBundle.load(copy, verify=False)  # explicit opt-out still works


def test_onnx_matches_checkpoint(assets, bundle_dir):
    torch_model = TorchAgePredictor(assets["checkpoint"])
    onnx_model = OnnxAgePredictor(ModelBundle.load(bundle_dir).model_path)
    for batch in (1, 3):  # the exported batch axis must be dynamic
        x = np.random.default_rng(batch).random((batch, 1, 160, 192, 160), dtype=np.float32) * 100
        got = onnx_model.predict(x)
        assert got.shape == (batch,)
        np.testing.assert_allclose(got, torch_model.predict(x), atol=1e-2)


# --------------------------------------------------------------- preprocessing
def test_preprocessing_is_identical_to_training_cache(assets, bundle_dir):
    """For an image already in template space, our tensor must equal what generate_ptfiles.py stored."""
    import torchio as tio

    # --- reference: copied from generate_ptfiles.py (augmentation removed) ---
    preprocess = tio.Compose([
        tio.Lambda(clean_image_data, types_to_apply=[tio.INTENSITY]),
        tio.RescaleIntensity(out_min_max=(0, 1), percentiles=(0.5, 99.5)),
        tio.HistogramStandardization({"t1": np.load(assets["landmarks"])}),
        tio.Mask(masking_method="brain"),
        tio.CropOrPad(target_shape=(160, 192, 160), padding_mode=0),
    ], exclude=["brain"])
    brain_mask = tio.ScalarImage(assets["mask"])
    brain_mask = tio.LabelMap(tensor=(brain_mask.data > .1).float(), affine=brain_mask.affine)
    sample = preprocess(tio.Subject(t1=tio.ScalarImage(assets["in_space"]), brain=brain_mask))
    expected = sample.t1.data.to(torch.float16).unsqueeze(0).float().numpy()

    pre = Preprocessor(**ModelBundle.load(bundle_dir).preprocessor_kwargs())
    got = pre.run(assets["in_space"], skip_bias_correction=True, skip_registration=True)
    assert got.tensor.shape == (1, 1, 160, 192, 160)
    np.testing.assert_array_equal(got.tensor, expected)


def test_skip_registration_on_native_image_fails_clearly(assets, bundle_dir):
    pre = Preprocessor(**ModelBundle.load(bundle_dir).preprocessor_kwargs())
    with pytest.raises(PreprocessingError, match="template/mask grid"):
        pre.run(assets["raw"], skip_bias_correction=True, skip_registration=True)


# ------------------------------------------------------------------ end to end
@pytest.mark.slow
def test_full_pipeline_on_raw_scan(assets, bundle_dir, tmp_path):
    pipe = BrainAgePipeline(bundle_dir, providers=["CPUExecutionProvider"], num_threads=4)
    res = pipe.predict(assets["raw"], chronological_age=60, subject_id="sub-02",
                       save_preprocessed_dir=tmp_path / "pp")
    assert res.status == "ok" and np.isfinite(res.predicted_age)
    assert res.brain_age_gap == pytest.approx(res.predicted_age - 60, abs=1e-3)
    assert res.steps[:2] == ["n4_bias_correction", "registration:antsRegistrationSyNQuick.sh -t a"]

    # registration quality: the registered scan must overlap the template
    reg = nib.load(res.saved_files["registered"]).get_fdata()
    tpl = nib.load(assets["template"]).get_fdata()
    assert reg.shape == tpl.shape
    corr = np.corrcoef(reg.ravel(), tpl.ravel())[0, 1]
    assert corr > 0.85, corr

    # the saved model input is exactly what went into the network
    model_input = nib.load(res.saved_files["model_input"]).get_fdata()
    assert model_input.shape == (160, 192, 160)


@pytest.mark.slow
def test_cli_batch_with_list_and_error_isolation(assets, bundle_dir, tmp_path):
    lst = tmp_path / "subjects.tsv"
    lst.write_text("subject_id\tpath\tage\n"
                   f"sub-01\t{assets['in_space']}\t55.7\n"
                   f"sub-missing\t{tmp_path / 'nope.nii.gz'}\t\n")
    out = tmp_path / "results.json"
    code = cli(["predict", "--list", str(lst), "--bundle", str(bundle_dir), "--cpu",
                "--skip-registration", "--output", str(out)])
    assert code == 1  # one image failed
    res = json.loads(out.read_text())
    assert [r["status"] for r in res] == ["ok", "error"]
    assert res[0]["subject_id"] == "sub-01" and res[0]["chronological_age"] == 55  # 55.7 rounded down
    assert res[0]["brain_age_gap"] == pytest.approx(res[0]["predicted_age"] - 55, abs=1e-3)

    tsv = tmp_path / "results.tsv"
    assert cli(["predict", str(assets["in_space"]), "--bundle", str(bundle_dir), "--cpu",
                "--skip-registration", "--skip-bias-correction", "--age", "40.9", "-o", str(tsv)]) == 0
    header, row = tsv.read_text().strip().split("\n")
    assert header.split("\t")[:3] == ["subject_id", "input_path", "predicted_age"]
    values = dict(zip(header.split("\t"), row.split("\t")))
    assert float(values["chronological_age"]) == 40  # 40.9 rounded down
    assert float(values["brain_age_gap"]) == pytest.approx(float(values["predicted_age"]) - 40, abs=1e-3)


# ------------------------------------------------------------ review fixes
def test_manifest_must_checksum_every_asset(bundle_dir, tmp_path):
    copy = tmp_path / "b"
    shutil.copytree(bundle_dir, copy)
    manifest = json.loads((copy / "manifest.json").read_text())
    del manifest["files"]["t1_landmarks.npy"]
    (copy / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(BundleError, match="no checksum"):
        ModelBundle.load(copy)
    manifest["files"] = {}
    (copy / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(BundleError, match="no checksum"):
        ModelBundle.load(copy, verify=False)


def test_export_rejects_non_finite_model(assets, tmp_path):
    from brainage.export import export_bundle

    ckpt = torch.load(assets["checkpoint"], weights_only=False)
    ckpt["state_dict"]["classifier.4.bias"] = torch.tensor([float("nan")])
    bad = tmp_path / "nan.ckpt"
    torch.save(ckpt, bad)
    out = tmp_path / "bundle"
    with pytest.raises(RuntimeError, match="NaN"):
        export_bundle(bad, assets["landmarks"], assets["template"], assets["mask"], out, version="0.0.0")
    assert not out.exists()  # no half-written bundle left behind


def test_unique_output_stems():
    from brainage.pipeline import unique_output_stems

    paths = ["/d/a/T1w.nii.gz", "/d/b/T1w.nii.gz", "/d/sub-01_T1w.nii.gz", "/x/a/T1w.nii", "/d/c.nii.gz"]
    stems = unique_output_stems(paths, [None, None, None, None, "sub-09"])
    assert stems == ["a_T1w_1", "b_T1w", "sub-01", "a_T1w_2", "sub-09"]
    assert len(set(stems)) == len(stems)


def test_batch_qc_outputs_do_not_collide(assets, bundle_dir, tmp_path):
    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
        shutil.copy(assets["in_space"], tmp_path / sub / "T1w.nii.gz")
    pipe = BrainAgePipeline(bundle_dir, providers=["CPUExecutionProvider"])
    res = pipe.predict_many([tmp_path / "a" / "T1w.nii.gz", tmp_path / "b" / "T1w.nii.gz"],
                            skip_bias_correction=True, skip_registration=True,
                            save_preprocessed_dir=tmp_path / "qc", fail_fast=True)
    files = [f for r in res for f in r.saved_files.values()]
    assert len(set(files)) == 4 and all(Path(f).is_file() for f in files)


# ------------------------------------------- chronological age rounded down
def test_floor_age():
    from brainage.pipeline import floor_age

    assert floor_age(63.9) == 63.0 and floor_age("63.9") == 63.0 and floor_age(" 70 ") == 70.0
    assert floor_age(63) == 63.0 and floor_age(0.4) == 0.0 and floor_age(np.float32(45.99)) == 45.0
    for missing in (None, "", "  ", float("nan"), np.nan):
        assert floor_age(missing) is None
    for bad in ("abc", "inf", float("-inf"), -1, "-0.5"):
        with pytest.raises(ValueError, match="Chronological age"):
            floor_age(bad)


class _FakePreprocessor:
    def run(self, image_path, **kwargs):
        if "unreadable" in str(image_path):
            raise RuntimeError("cannot read image")
        return SimpleNamespace(tensor=np.zeros((1, 1, 2, 2, 2), np.float32), timings={}, steps=[],
                               saved_files={})


class _FakePredictor:
    def predict(self, x):
        return np.array([66.4], dtype=np.float32)


def _fake_pipeline():
    """BrainAgePipeline without a bundle: only the age handling is under test."""
    pipe = BrainAgePipeline.__new__(BrainAgePipeline)
    pipe.bundle = SimpleNamespace(name="fake", version="0")
    pipe.preprocessor, pipe.predictor = _FakePreprocessor(), _FakePredictor()
    return pipe


def test_api_rounds_chronological_age_down():
    pipe = _fake_pipeline()
    res = pipe.predict("sub-01_T1w.nii.gz", chronological_age=63.9)
    assert res.chronological_age == 63.0
    assert res.predicted_age == pytest.approx(66.4)  # the prediction itself is not rounded
    assert res.brain_age_gap == pytest.approx(66.4 - 63, abs=1e-3)

    many = pipe.predict_many(["a.nii.gz", "unreadable.nii.gz", "c.nii.gz", "d.nii.gz", "e.nii.gz"],
                             chronological_ages=[45.99, 70.5, None, float("nan"), -2])
    assert [r.status for r in many] == ["ok", "error", "ok", "ok", "error"]
    assert [r.chronological_age for r in many] == [45.0, 70.0, None, None, None]
    assert many[0].brain_age_gap == pytest.approx(66.4 - 45, abs=1e-3)
    assert many[2].brain_age_gap is None and many[3].brain_age_gap is None
    assert "Chronological age" in many[4].error


def test_cli_rounds_chronological_age_down(tmp_path):
    from brainage.cli import _collect_inputs

    lst = tmp_path / "subjects.csv"
    lst.write_text("path,age,subject_id\na.nii.gz,63.9,sub-01\nb.nii.gz,,sub-02\nc.nii.gz,70,sub-03\n")
    _, ages, ids = _collect_inputs(SimpleNamespace(list=str(lst), inputs=[], age=None))
    assert ages == [63.0, None, 70.0] and ids == ["sub-01", "sub-02", "sub-03"]

    _, ages, _ = _collect_inputs(SimpleNamespace(list=None, inputs=[str(tmp_path / "x.nii.gz")], age=40.9))
    assert ages == [40.0]

    lst.write_text("path,age\na.nii.gz,63\nb.nii.gz,-3\n")
    with pytest.raises(ValueError, match="line 3"):
        _collect_inputs(SimpleNamespace(list=str(lst), inputs=[], age=None))


@pytest.mark.parametrize("text", ["\ufeffpath,age,subject_id\r\na.nii.gz,63.9,Zoé\r\n", "\ufeffpath;age;subject_id\r\na.nii.gz;63,9;Zoé\r\n"])
def test_list_saved_by_excel(tmp_path, text):
    from brainage.cli import _collect_inputs

    lst = tmp_path / "subjects.csv"
    lst.write_bytes(text.encode("utf-8"))
    paths, ages, ids = _collect_inputs(SimpleNamespace(list=str(lst), inputs=[], age=None))
    assert paths == [tmp_path / "a.nii.gz"] and ages == [63.0] and ids == ["Zoé"]


# ----------------------------------------------------------- output file
@pytest.mark.parametrize("suffix", [".tsv", ".json"])
def test_interrupted_batch_keeps_its_results(tmp_path, monkeypatch, suffix):
    """Killed or stopped with Ctrl-C at the third image: the first two are in the file."""
    pipeline, out = _fake_pipeline(), tmp_path / "new" / f"results{suffix}"
    predict = pipeline.predict

    def stopped_at_c(path, **kwargs):
        if str(path) == "c.nii.gz":
            raise KeyboardInterrupt
        return predict(path, **kwargs)

    monkeypatch.setattr(pipeline, "predict", stopped_at_c)
    monkeypatch.setattr("brainage.pipeline.BrainAgePipeline", lambda *a, **k: pipeline)
    with pytest.raises(KeyboardInterrupt):
        cli(["predict", "a.nii.gz", "b.nii.gz", "c.nii.gz", "-o", str(out)])
    assert "b.nii.gz" in out.read_text() and "c.nii.gz" not in out.read_text()
    assert len(json.loads(out.read_text()) if suffix == ".json" else out.read_text().splitlines()[1:]) == 2


def test_unwritable_output_stops_before_the_first_image(tmp_path, monkeypatch):
    pipeline, calls = _fake_pipeline(), []
    monkeypatch.setattr(pipeline, "predict", lambda *a, **k: calls.append(a))
    monkeypatch.setattr("brainage.pipeline.BrainAgePipeline", lambda *a, **k: pipeline)
    (tmp_path / "taken.tsv").mkdir()                                              # a folder has this name
    assert cli(["predict", "a.nii.gz", "-o", str(tmp_path / "taken.tsv")]) == 2 and calls == []


# ----------------------------------------------------------- folders, --fail-fast
def test_folder_input_takes_t1w_only(tmp_path):
    from brainage.cli import _collect_inputs, build_parser

    for name in ("sub-01/anat/sub-01_T1w.nii.gz", "sub-02/anat/sub-02_T1w.nii", "sub-01/anat/sub-01_T2w.nii.gz",
                 "sub-01/anat/sub-01_T1w.json", "derivatives/x/sub-01_desc-preproc_T1w.nii.gz", "other.nii.gz"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()

    def names(*argv):
        return [p.name for p in _collect_inputs(build_parser().parse_args(["predict", *map(str, argv)]))[0]]

    assert names(tmp_path) == ["sub-01_T1w.nii.gz", "sub-02_T1w.nii"]
    assert names(tmp_path, "--pattern", "*") == ["other.nii.gz", "sub-01_T1w.nii.gz", "sub-01_T2w.nii.gz",
                                                 "sub-02_T1w.nii"]
    assert names(tmp_path / "derivatives") == ["sub-01_desc-preproc_T1w.nii.gz"]  # asked for explicitly
    assert names(tmp_path / "other.nii.gz") == ["other.nii.gz"]                   # a file is always taken


def test_fail_fast_keeps_results_and_returns_1(tmp_path, monkeypatch):
    monkeypatch.setattr("brainage.pipeline.BrainAgePipeline", lambda *a, **k: _fake_pipeline())
    out = tmp_path / "results.tsv"
    images = ["a.nii.gz", "unreadable.nii.gz", "c.nii.gz"]
    assert cli(["predict", *images, "--fail-fast", "-o", str(out)]) == 1
    rows = [line.split("\t") for line in out.read_text().splitlines()[1:]]
    assert [r[1] for r in rows] == images[:2] and [r[5] for r in rows] == ["ok", "error"]
    assert cli(["predict", *images, "-o", str(out)]) == 1                         # without it, all are processed
    assert len(out.read_text().splitlines()) == 4
    with pytest.raises(RuntimeError, match="cannot read"):
        _fake_pipeline().predict_many(images, fail_fast=True)                     # the Python API still raises


def test_compiled_lightning_checkpoint(assets, tmp_path):
    from brainage.model import load_lightning_checkpoint

    ckpt = torch.load(assets["checkpoint"], weights_only=False)
    ckpt["state_dict"] = {f"model._orig_mod.{k}": v for k, v in ckpt["state_dict"].items()}
    torch.save(ckpt, tmp_path / "compiled.ckpt")
    assert load_lightning_checkpoint(tmp_path / "compiled.ckpt")[1]["channel_number"] == 8


def test_registration_command_matches_conversion_script():
    """Flags of `antsRegistrationSyNQuick.sh -d 3 -t a`, as used to build the training derivatives."""
    from brainage.preprocessing import syn_quick_affine_args

    args = syn_quick_affine_args("F", "M", "out_", "W", "IW")
    flags = dict(zip(args[::2], args[1::2]))  # last occurrence wins for repeated stage flags
    assert flags["--winsorize-image-intensities"] == "[0.005,0.995]"
    assert flags["--use-histogram-matching"] == "0"
    assert flags["--initial-moving-transform"] == "[F,M,1]"
    assert flags["--interpolation"] == "Linear"
    assert [args[i + 1] for i, a in enumerate(args) if a == "--transform"] == ["Rigid[0.1]", "Affine[0.1]"]
    assert [args[i + 1] for i, a in enumerate(args) if a == "--metric"] == ["MI[F,M,1,32,Regular,0.25]"] * 2
    assert [args[i + 1] for i, a in enumerate(args) if a == "--convergence"] == ["[1000x500x250x0,1e-6,10]"] * 2
    assert flags["--random-seed"] == "123"
    assert not any(a.startswith("SyN") for a in args)
