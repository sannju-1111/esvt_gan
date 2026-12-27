"""Synthetic-data tests with known answers. Run:  python -m pytest esvt_extensions/tests -q"""
import numpy as np
import pytest
import torch
from scipy import ndimage

from esvt_extensions import adaptive, atlas, degradation, mesh, metrics, nested, stats, uncertainty


def ball(shape=(48, 48, 48), centre=(24, 24, 24), r=10.0):
    z, y, x = np.indices(shape)
    return (z - centre[0]) ** 2 + (y - centre[1]) ** 2 + (x - centre[2]) ** 2 <= r ** 2


def box(shape=(40, 40, 40), lo=(10, 10, 10), hi=(30, 30, 30)):
    m = np.zeros(shape, bool)
    m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
    return m


# ---------------------------------------------------------------- metrics
def test_dice_identical_and_disjoint():
    a = box()
    assert metrics.dice(a, a) == 1.0
    assert metrics.dice(a, np.roll(a, 20, axis=0)) == 0.0  # 30..50 wraps to 0..10: no overlap


def test_hd95_shifted_box_equals_shift():
    a = box()
    b = np.roll(a, 2, axis=2)
    assert metrics.hd95(a, b) == pytest.approx(2.0)
    assert metrics.hd95(a, b, spacing=(1, 1, 1.5)) == pytest.approx(3.0)


def test_hd95_is_percentile_not_max():
    a = box()
    b = a.copy()
    b[5, 20, 20] = True  # one outlier voxel 5 mm away
    assert metrics.hd95(a, b) < 5.0


def test_empty_mask_conventions():
    e, a = np.zeros((10, 10, 10), bool), box((10, 10, 10), (2, 2, 2), (6, 6, 6))
    assert metrics.dice(e, e) == 1.0 and metrics.hd95(e, e) == 0.0
    assert metrics.dice(e, a) == 0.0 and metrics.hd95(e, a) == metrics.EMPTY_HD
    assert np.isnan(metrics.assd(e, a)) and metrics.nsd(e, a) == 0.0


def test_nsd_tolerance():
    a = box()
    b = np.roll(a, 2, axis=2)
    assert metrics.nsd(a, b, tolerance_mm=2.0) == 1.0
    assert metrics.nsd(a, b, tolerance_mm=1.0) < 1.0


def test_regions_and_aggregate_mean_is_unweighted():
    lab = np.zeros((20, 20, 20), np.uint8)
    lab[5:15, 5:15, 5:15] = 2
    lab[7:13, 7:13, 7:13] = 1
    lab[9:11, 9:11, 9:11] = 4
    reg = metrics.regions_from_labels(lab)
    assert reg["ET"].sum() < reg["TC"].sum() < reg["WT"].sum()
    case = metrics.evaluate_case(reg, reg)
    agg = metrics.aggregate([case, case])
    assert agg["Mean"]["dice"][0] == pytest.approx(1.0)
    fake = [{r: {"dice": d} for r, d in zip(metrics.REGIONS, (0.941, 0.974, 0.968))}]
    assert metrics.aggregate(fake)["Mean"]["dice"][0] == pytest.approx(0.961, abs=5e-4)


# ---------------------------------------------------------------- degradation
def test_thick_slices_shapes_and_interp_exact_on_ramp():
    ramp = np.broadcast_to(np.arange(40, dtype=np.float32), (2, 8, 8, 40)).copy()
    low, centres = degradation.simulate_thick_slices(ramp, 5, axis=-1)
    assert low.shape == (2, 8, 8, 8)
    assert np.allclose(low[0, 0, 0], centres)  # block mean of a ramp = block centre
    interp = degradation.linear_interpolation_baseline(low, centres, 40, axis=-1)
    inner = (np.arange(40) >= centres[0]) & (np.arange(40) <= centres[-1])
    assert np.allclose(interp[0, 0, 0][inner], np.arange(40)[inner])


def test_degrade_conditioning_channels():
    x = np.random.default_rng(0).random((4, 16, 16, 20)).astype(np.float32)
    cond, interp, mask, avail = degradation.degrade(x, thickness=5, drop=["T1ce"])
    assert cond.shape == (9, 16, 16, 20)  # 2C + 1
    assert mask.sum() == 4 and avail.tolist() == [1, 0, 1, 1]
    assert np.all(cond[1] == 0)  # dropped T1ce
    assert np.all(cond[4][..., mask == 0] == 0) and np.all(cond[4][..., mask == 1] == 1)
    assert np.all(cond[6] == 0) and np.all(cond[5] == 1)


# ---------------------------------------------------------------- nested head
def test_nested_probs_always_nested_and_loss_backprops():
    torch.manual_seed(0)
    head = nested.NestedRegionHead(8)
    f = torch.randn(2, 8, 6, 6, 6, requires_grad=True)
    p = head(f)
    et, tc, wt = p[:, 0], p[:, 1], p[:, 2]
    assert torch.all(et <= tc + 1e-7) and torch.all(tc <= wt + 1e-7)
    for tau in (0.1, 0.5, 0.9):
        v = nested.nesting_violation((et > tau).numpy(), (tc > tau).numpy(), (wt > tau).numpy())
        assert v["violating_voxels"] == 0
    lab = torch.randint(0, 3, (2, 6, 6, 6))
    lab[lab == 3] = 4
    loss = nested.nested_loss(p, nested.regions_to_target(lab))
    loss.backward()
    assert torch.isfinite(loss) and f.grad is not None and torch.isfinite(f.grad).all()


def test_violation_detects_non_nested():
    tc = box((10, 10, 10), (2, 2, 2), (6, 6, 6))
    et = np.roll(tc, 3, axis=0)
    assert nested.nesting_violation(et, tc, tc)["violating_voxels"] > 0


# ---------------------------------------------------------------- uncertainty
class TinyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = torch.nn.Conv3d(1, 4, 3, padding=1)
        self.drop = torch.nn.Dropout3d(0.5)
        self.head = nested.NestedRegionHead(4)

    def forward(self, x):
        return self.head(self.drop(torch.relu(self.c1(x))))


def test_mc_predict_shapes_and_variance():
    torch.manual_seed(0)
    net = TinyNet()
    x = torch.randn(1, 1, 8, 8, 8)
    s = uncertainty.mc_predict(net, x, n_samples=6, mc_dropout=True, tta=True)
    assert s.shape == (6, 1, 3, 8, 8, 8)
    summ = uncertainty.summarise(s)
    assert summ["std"].max() > 0 and (summ["mutual_info"] >= 0).all()
    assert not net.drop.training  # restored to eval mode


def test_uncertainty_margin_on_blurred_ball():
    prob = ndimage.gaussian_filter(ball().astype(float), 2.0)
    out = uncertainty.uncertainty_margin(prob, nominal=0.5, envelope=0.05)
    assert out["envelope_mask"].sum() > out["nominal_mask"].sum()
    assert len(out["margin_mm"]) == len(out["verts"]) > 0
    assert 1.0 < np.median(out["margin_mm"]) < 6.0  # ~ 1.65 sigma of a 2-voxel blur
    cov = uncertainty.margin_coverage(out["envelope_mask"], ball(), out["nominal_mask"])
    assert cov["voxel_coverage"] == 1.0 and cov["extra_volume_ml"] > 0


def test_ece_and_auroc():
    rng = np.random.default_rng(0)
    p = rng.random(200000)
    y = rng.random(200000) < p  # perfectly calibrated
    assert uncertainty.expected_calibration_error(p, y) < 0.01
    err = rng.random(5000) < 0.2
    u_good = err + rng.normal(0, 0.1, 5000)
    assert uncertainty.uncertainty_error_auroc(u_good, err) > 0.95
    assert abs(uncertainty.uncertainty_error_auroc(rng.random(5000), err) - 0.5) < 0.05


def test_fixed_margin_radius():
    m = ball(r=5)
    grown = uncertainty.fixed_margin(m, 3.0)
    assert grown.sum() == pytest.approx(ball(r=8).sum(), rel=0.08)


# ---------------------------------------------------------------- mesh
def test_mesh_volume_and_smoothing(tmp_path):
    r = 12.0
    m = ball((64, 64, 64), (32, 32, 32), r)
    verts, faces = mesh.mask_to_mesh(m)
    true_ml = 4 / 3 * np.pi * r ** 3 / 1000
    assert mesh.mesh_volume_ml(verts, faces) == pytest.approx(true_ml, rel=0.05)
    lap = mesh.smoothing_effect(m, method="laplacian", iterations=30, mu=0.5)
    tau = mesh.smoothing_effect(m, method="taubin", iterations=30)
    assert lap["volume_change_pct"] < 0
    assert abs(tau["volume_change_pct"]) < abs(lap["volume_change_pct"])
    stl = mesh.save_stl(tmp_path / "t.stl", verts, faces)
    assert stl.stat().st_size == 84 + 50 * len(faces)
    obj = mesh.save_obj(tmp_path / "t.obj", verts, faces, vertex_values=np.zeros(len(verts)))
    assert obj.read_text().count("\nf ") == len(faces)


def test_mesh_surface_distance_shift():
    a = box((40, 40, 40))
    va, _ = mesh.mask_to_mesh(a)
    vb, _ = mesh.mask_to_mesh(np.roll(a, 3, axis=1))
    d = mesh.mesh_surface_distances(va, vb)
    assert 0 < d["assd"] <= 3.0 and d["hd95"] == pytest.approx(3.0, abs=0.6)


# ---------------------------------------------------------------- atlas, adaptive, stats
def test_region_proximity():
    lab = np.zeros((40, 40, 40), np.int16)
    lab[30:35, 10:30, 10:30] = 7
    tumour = box((40, 40, 40), (10, 10, 10), (20, 30, 30))
    res = atlas.region_proximity(tumour, lab, {"motor": [7]})
    assert res["motor"]["distance_mm"] == pytest.approx(11.0) and res["motor"]["overlap_ml"] == 0.0
    v, _ = mesh.mask_to_mesh(tumour)
    assert atlas.vertex_distance_to_region(v, lab, [7]).min() <= 12.0


def test_adaptive_decision():
    assert not adaptive.needs_completion((1, 1, 1), adaptive.REQUIRED).run_phase1
    d = adaptive.needs_completion((1, 1, 5), ("T1", "T2", "FLAIR"))
    assert d.run_phase1 and len(d.reasons) == 2
    calls = []
    out, dec = adaptive.run_adaptive(1, (1, 1, 1), adaptive.REQUIRED,
                                     lambda x: calls.append("p1") or x, lambda x: x + 1)
    assert out == 2 and calls == [] and not dec.run_phase1


def test_stats():
    rng = np.random.default_rng(1)
    base = rng.normal(0.9, 0.03, 60)
    mean, lo, hi = stats.bootstrap_ci(base, n_boot=2000)
    assert lo < mean < hi
    res = stats.paired_tests({"ours": base + 0.02, "a": base, "b": base + 0.02 + rng.normal(0, 1e-3, 60)}, "ours")
    assert res["a"]["p_holm"] < 0.001 and res["b"]["p_holm"] > 0.01
    assert stats.holm({"x": 0.01, "y": 0.04}) == {"x": 0.02, "y": 0.04}
    strata = stats.stratify_by_volume(np.arange(30.0), np.arange(30.0))
    assert [s["n"] for s in strata] == [10, 10, 10]
    t = stats.benchmark(lambda: sum(range(1000)), repeats=5)
    assert t["mean_ms"] >= 0


# ---------------------------------------------------------------- generator losses
def test_sobel_and_generator_loss():
    from esvt_extensions import losses
    flat = torch.ones(1, 2, 8, 8, 8)
    assert losses.sobel_magnitude(flat).max() < 1e-3          # no edges in a constant image
    step = torch.zeros(1, 1, 8, 8, 8); step[..., 4:] = 1.0
    g = losses.sobel_magnitude(step)[0, 0]
    assert g[:, :, 3:5].min() > 1.0 and g[:, :, :2].max() < 1e-3  # edge found only at the step
    real = torch.rand(1, 4, 8, 8, 8)
    fake = real.clone().requires_grad_(True)
    out = losses.generator_loss(torch.zeros(1, 1, 2, 2, 2), real, fake)
    assert out["rec"].item() == 0.0 and out["edge"].item() < 1e-3
    blurred = torch.nn.functional.avg_pool3d(real, 3, 1, 1).requires_grad_(True)
    out2 = losses.generator_loss(torch.zeros(1, 1, 2, 2, 2), real, blurred,
                                 missing_mask=torch.ones(1, 1, 8, 8, 8))
    out2["total"].backward()
    assert out2["edge"] > 0 and blurred.grad is not None
    d = losses.discriminator_loss(torch.full((1, 1, 2, 2, 2), 5.0), torch.full((1, 1, 2, 2, 2), -5.0))
    assert d < 0.01
