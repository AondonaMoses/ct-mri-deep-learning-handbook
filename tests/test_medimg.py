import numpy as np
import pytest
import torch

from medimg import geometry, io, metrics, physics, preprocessing as pp, synthetic as syn
from medimg.data import patient_level_split
from medimg.models import UNet, SmallCNN
from medimg.training import DiceCELoss, predict
from medimg.visualization import get_slice


@pytest.fixture(scope="module")
def ct():
    return syn.make_ct_phantom(spacing=(4.0, 4.0, 5.0), seed=1)


@pytest.fixture(scope="module")
def brain():
    return syn.make_brain_phantom(spacing=(3.0, 3.0, 3.0), seed=1)


def test_ct_hu_values(ct):
    hu, tissue = ct["hu"], ct["tissue"]
    assert abs(np.median(hu[tissue == 0]) + 1000) < 30
    assert abs(np.median(hu[tissue == syn.CT_TISSUES["fat"][0]]) + 100) < 30
    assert np.median(hu[tissue == syn.CT_TISSUES["cortical_bone"][0]]) > 400


def test_mri_contrast_rules(brain):
    t = brain["tissue"]
    t1 = syn.simulate_mri(t, "T1", noise=0)
    t2 = syn.simulate_mri(t, "T2", noise=0)
    flair = syn.simulate_mri(t, "FLAIR", noise=0)
    csf, gm, wm = (t == 3), (t == 4), (t == 5)
    assert t1[wm].mean() > t1[gm].mean() > t1[csf].mean()
    assert t2[csf].mean() > t2[gm].mean() > t2[wm].mean()
    assert flair[csf].mean() < flair[wm].mean()


def test_dwi_adc_restriction():
    p = syn.make_brain_phantom(spacing=(3.0, 3.0, 3.0), tumour=False, seed=2)
    m = syn.add_lesion(p, "infarct", seed=2)
    dwi = syn.simulate_mri(p["tissue"], "DWI", noise=0)
    adc = syn.simulate_mri(p["tissue"], "ADC", noise=0, blur=0)
    wm = p["tissue"] == 5
    assert dwi[m].mean() > dwi[wm].mean()
    assert adc[m].mean() < adc[wm].mean()


def test_flair_null_ti():
    ti = syn.flair_null_ti(4000.0, 1e9)
    assert abs(ti - 4000.0 * np.log(2)) < 1e-6


def test_dicom_round_trip(tmp_path, ct):
    io.write_dicom_series(ct["hu"], ct["affine"], tmp_path / "dcm")
    vol, aff, ds = io.read_dicom_series(tmp_path / "dcm")
    assert ds.Modality == "CT"
    vol_ras, aff_ras = geometry.reorient(vol, aff, "RAS")
    assert np.allclose(aff_ras, ct["affine"], atol=1e-3)
    assert np.abs(vol_ras - ct["hu"]).max() <= 1.0


def test_sitk_matches_pydicom(tmp_path, ct):
    io.write_dicom_series(ct["hu"], ct["affine"], tmp_path / "dcm")
    vol, aff, _ = io.read_dicom_series(tmp_path / "dcm")
    _, arr = io.read_with_sitk(tmp_path / "dcm")
    assert np.allclose(arr.transpose(2, 1, 0), vol)


def test_nifti_round_trip(tmp_path, brain):
    path = io.save_nifti(brain["tumour"], brain["affine"], tmp_path / "lab.nii.gz", dtype=np.uint8)
    data, aff, _ = io.load_nifti(path)
    assert np.array_equal(data, brain["tumour"])
    assert geometry.orientation_codes(aff) == "RAS"


def test_reorient_is_lossless(brain):
    data, aff = geometry.reorient(brain["tissue"], brain["affine"], "LPS")
    assert geometry.orientation_codes(aff) == "LPS"
    back, aff2 = geometry.reorient(data, aff, "RAS")
    assert np.array_equal(back, brain["tissue"]) and np.allclose(aff2, brain["affine"])


def test_world_voxel_inverse(brain):
    ijk = np.array([[3, 4, 5], [10, 2, 7]])
    xyz = geometry.voxel_to_world(brain["affine"], ijk)
    assert np.allclose(geometry.world_to_voxel(brain["affine"], xyz), ijk)


def test_window():
    x = np.array([-1000.0, -160.0, 40.0, 240.0, 1000.0])
    assert np.allclose(pp.apply_window(x, 40, 400), [0, 0, 0.5, 1, 1])


def test_resample_labels_stay_integer(brain):
    out, sp = pp.resample_to_spacing(brain["tumour"], (3, 3, 3), (2, 2, 2), is_label=True)
    assert set(np.unique(out)) <= set(np.unique(brain["tumour"]))


def test_update_affine_keeps_centre(brain):
    vol = brain["tissue"]
    out, sp = pp.resample_to_spacing(vol.astype(float), (3, 3, 3), (1.5, 1.5, 1.5))
    new_aff = pp.update_affine_for_spacing(brain["affine"], (3, 3, 3), sp)
    c_old = geometry.voxel_to_world(brain["affine"], (np.array(vol.shape) - 1) / 2)
    c_new = geometry.voxel_to_world(new_aff, (np.array(out.shape) - 1) / 2)
    assert np.allclose(c_old, c_new, atol=1e-6)


def test_zscore_in_mask():
    rng = np.random.default_rng(0)
    img = rng.normal(500, 50, (20, 20, 20))
    mask = np.zeros_like(img)
    mask[5:15, 5:15, 5:15] = 1
    z = pp.zscore(img, mask)
    assert abs(z[mask > 0].mean()) < 1e-5 and abs(z[mask > 0].std() - 1) < 1e-3


def test_metrics():
    a = np.zeros((20, 20), bool)
    a[5:15, 5:15] = True
    assert metrics.dice(a, a) == 1.0
    assert metrics.dice(a, np.zeros_like(a)) == 0.0
    assert metrics.hausdorff95(a, a) == 0.0
    b = np.roll(a, 2, axis=0)
    assert metrics.hausdorff95(a, b, (1, 1)) == pytest.approx(2.0)
    assert metrics.hausdorff95(a, b, (3, 1)) == pytest.approx(6.0)
    assert metrics.roc_auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == pytest.approx(0.75)


def test_patient_split_is_disjoint():
    ids = [f"p{i // 3}" for i in range(60)]
    tr, va, te = patient_level_split(ids, 0.2, 0.2, seed=1)
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert tr | va | te == set(ids)


def test_radiological_display():
    vol = np.zeros((10, 8, 6))
    vol[9, 4, 3] = 1.0
    sl = get_slice(vol, "axial", 3)
    assert sl.shape == (8, 10)
    assert sl[:, 0].max() == 1.0


def test_larmor():
    assert physics.larmor_mhz(1.5) == pytest.approx(63.87, abs=0.01)


def test_models_shapes():
    unet = UNet(in_channels=2, out_channels=3, dims=3, features=(4, 8, 16))
    assert unet(torch.zeros(1, 2, 16, 16, 16)).shape == (1, 3, 16, 16, 16)
    unet2d = UNet(in_channels=1, out_channels=2, dims=2, features=(4, 8))
    assert unet2d(torch.zeros(2, 1, 32, 32)).shape == (2, 2, 32, 32)
    assert SmallCNN(1, 2)(torch.zeros(3, 1, 64, 64)).shape == (3, 2)


def test_predict_pads_odd_shapes():
    unet = UNet(in_channels=1, out_channels=2, dims=3, features=(4, 8, 16))
    probs = predict(unet, np.zeros((1, 13, 17, 11), np.float32), multiple=4)
    assert probs.shape == (2, 13, 17, 11)
    assert np.allclose(probs.sum(0), 1, atol=1e-5)


def test_dice_ce_loss_decreases_for_perfect_prediction():
    target = torch.zeros(1, 8, 8, 8, dtype=torch.long)
    target[0, 2:6, 2:6, 2:6] = 1
    perfect = torch.nn.functional.one_hot(target, 2).movedim(-1, 1).float() * 20
    loss = DiceCELoss(2)
    assert loss(perfect, target) < loss(torch.zeros(1, 2, 8, 8, 8), target)


def test_sample_registry_is_complete():
    from medimg import sample_data

    for key, entry in sample_data.SAMPLES.items():
        assert entry["url"].startswith("https://raw.githubusercontent.com/"), key
        assert entry["licence"] and entry["source"] and entry["modality"] in ("CT", "MR", "label"), key
    assert set(sample_data.ABDOMEN_LABELS.values()) == set(range(1, 12))
