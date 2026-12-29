"""Tes inti v0.2-v0.5: driver, demand, CA, validasi, ML, skenario, perencanaan."""
import json
from pathlib import Path

import numpy as np
import pytest

from conftest import make_vector, rect
from gdrc_landuse_sim.core import association as asc
from gdrc_landuse_sim.core import ca_engine as ca
from gdrc_landuse_sim.core import demand as dm
from gdrc_landuse_sim.core import conversion, fuzzy, landscape, mce, ml_models, simulation, spatial
from gdrc_landuse_sim.core import validation as va
from gdrc_landuse_sim.core.legend import Legend
from gdrc_landuse_sim.core.project import ProjectConfig
from gdrc_landuse_sim.core.raster_io import read_raster
from gdrc_landuse_sim.core.runner import run_change_analysis
from gdrc_landuse_sim.core.scenarios import Scenario, example_values, preset


# ------------------------------------------------------------------ fuzzy, AHP
def test_fuzzy_functions_known_values():
    x = np.array([0, 50, 100, 150], np.float32)
    assert np.allclose(fuzzy.membership(x, "linear_dec", 0, 100), [1, .5, 0, 0])
    assert np.allclose(fuzzy.membership(x, "sigmoid_inc", 0, 100), [0, .5, 1, 1], atol=1e-6)
    assert np.allclose(fuzzy.membership(x, "jshaped_inc", 0, 100), [.5, .8, 1, 1])
    assert np.allclose(fuzzy.membership(x, "jshaped_dec", 0, 100)[:3], [1, .8, .5])
    with pytest.raises(ValueError):
        fuzzy.membership(x, "linear_inc", 5, 5)


def test_ahp_matches_saaty_and_flags_inconsistency():
    A = np.array([[1, 3, 5], [1 / 3, 1, 3], [1 / 5, 1 / 3, 1]])
    w, cr = mce.ahp_weights(A)
    assert np.allclose(w, [0.6370, 0.2583, 0.1047], atol=1e-3) and cr == pytest.approx(0.0332, abs=2e-3)
    bad = np.array([[1, 9, 1 / 9], [1 / 9, 1, 9], [9, 1 / 9, 1]])
    assert mce.ahp_weights(bad)[1] > mce.CR_LIMIT


def test_wlc_negative_weight_inverts_and_empty_class_is_uniform():
    M = np.array([[1.0, 0.0], [0.0, 1.0]], np.float32)
    out = mce.wlc(M, np.array([[0.5, 1.0, 0], [-0.5, 0, 0]]))
    assert np.allclose(out[:, 0], [1.0, 0.0]) and np.allclose(out[:, 1], [1, 0]) and np.allclose(out[:, 2], 1)


# ------------------------------------------------------------------ spasial
def test_distance_and_neighbourhood():
    m = np.zeros((7, 7), bool)
    m[3, 3] = True
    d = spatial.euclidean_distance(m, 30, 30)
    assert d[3, 6] == pytest.approx(90) and d[0, 0] == pytest.approx(np.hypot(90, 90))
    s = spatial.neighbourhood_share(m, 3)
    assert s[3, 3] == 0 and s[2, 2] == pytest.approx(1 / 8) and s[0, 0] == 0
    v = spatial.neighbourhood_share(m, 5, "vonneumann")
    assert v[3, 5] == pytest.approx(1 / 12) and v[1, 1] == 0
    from scipy.ndimage import uniform_filter
    rng = np.random.default_rng(0)
    b = rng.random((40, 50)) > .5
    ref = (uniform_filter(b.astype(float), 5, mode="constant") * 25 - b) / 24
    assert np.allclose(spatial.neighbourhood_share(b, 5), ref, atol=1e-6)


def test_vector_reprojected_and_zone_values(tmp_path, series, planning_layers):
    from gdrc_landuse_sim.core.raster_io import read_grid
    g = read_grid(series[0]["T2"])
    z, vals = spatial.zone_raster(planning_layers["rtrw"], "zona", g)
    assert vals == ["Lindung", "Permukiman", "Pertanian"]
    assert vals[z[5, 5]] == "Lindung" and vals[z[5, 80]] == "Permukiman" and vals[z[5, 150]] == "Pertanian"
    lon, lat = g.center_lonlat()
    p = make_vector(tmp_path / "ll.gpkg", [(rect(lon - .001, lat - .001, lon + .001, lat + .001), {"a": "x"})], epsg=4326)
    m = spatial.rasterize_mask(p, g)
    r, c = np.nonzero(m)
    assert m.any() and abs(r.mean() - g.height / 2) < 2 and abs(c.mean() - g.width / 2) < 2


# ------------------------------------------------------------------ kuantitas
def test_largest_remainder_and_multiplier():
    assert dm.largest_remainder(np.array([1, 1, 1]), 10).sum() == 10
    P = np.array([[.8, .2], [.1, .9]])
    Q = dm.apply_multiplier(P, np.array([[1, 2.0], [1, 1]]))
    assert np.allclose(Q, [[.6, .4], [.1, .9]])
    assert np.allclose(dm.apply_multiplier(P, np.array([[1, 9.0], [1, 1]])).sum(1), 1)
    assert np.allclose(dm.apply_multiplier(P, None, np.array([[True, False], [True, True]]))[0], [1, 0])


def test_ipf_hits_both_margins():
    X, gap = dm.ipf(np.array([[8., 2, 1], [1, 5, 1], [1, 1, 9]]), np.array([50, 30, 20]), np.array([20, 50, 30]))
    assert np.allclose(X.sum(1), [50, 30, 20]) and np.allclose(X.sum(0), [20, 50, 30], atol=1e-3) and gap < 1e-4


def test_target_demand_reaches_emerging_class():
    counts = np.array([500, 500, 0])
    P = np.array([[.9, .1, 0], [0, 1, 0], [0, 0, 1.0]])
    allowed = np.ones((3, 3), bool)
    col, _ = dm.target_counts(counts, {2: 100}, 1.0, 1000)
    D, w = dm.step_matrix("hybrid", counts, P, 1, allowed, col)
    assert D[:, 2].sum() == pytest.approx(100, abs=1) and (D.sum(1) == counts).all()
    assert dm.step_matrix("trend", counts, P, 1, allowed)[0][:, 2].sum() == 0
    # kelas lain tetap mengikuti tren pada hybrid, dan diam pada target
    assert D[0, 1] > 30 and dm.step_matrix("target", counts, P, 1, allowed, col)[0][0, 1] == 0
    # sel terlarang tidak diminta; kekurangannya diambil dari kelas lain
    cap = np.array([[0, 500, 10], [500, 0, 500], [0, 0, 0]])
    D2, w2 = dm.step_matrix("hybrid", counts, P, 1, allowed, col, cap=cap, locked=np.zeros(3))
    assert D2[0, 2] <= 10 and D2[:, 2].sum() == pytest.approx(100, abs=1) and not w2
    # target mustahil dilaporkan
    assert dm.step_matrix("hybrid", counts, P, 1, allowed, col, cap=np.zeros((3, 3)), locked=counts)[1]


# ------------------------------------------------------------------ CA
def _field(h=80, w=90, k=4, seed=0):
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(seed)
    f = np.stack([gaussian_filter(rng.standard_normal((h, w)), 5) for _ in range(k)])
    return f, f.argmax(0).astype(np.int16)


@pytest.mark.parametrize("method", ["stepwise", "roulette"])
def test_ca_meets_demand_and_constraints(method):
    f, m = _field()
    h, w = m.shape
    cells = np.arange(h * w)
    P = np.full((4, 4), .03)
    np.fill_diagonal(P, .91)
    E = np.ones((4, 4))
    E[3, :3] = 0                                      # terbangun tidak kembali
    C = np.ones((h * w, 4), np.float32)
    C[: 20 * w] = 0                                   # hutan lindung
    pot = np.clip(f.reshape(4, -1).T / f.std() + 2, .01, None).astype(np.float32)
    prm = ca.CAParams(method=method, alpha=0.3 if method == "roulette" else 0)
    prev = m.ravel()
    for cur, rep in ca.simulate(prev, cells, (h, w), P, 5, 2020, [2025, 2030], prm, E, ca.DemandPlan(), lambda c: pot, C):
        tol = 0 if method == "stepwise" else 8
        assert np.abs(rep.shortfall).max() <= tol, rep.shortfall
        assert (cur[: 20 * w] == m.ravel()[: 20 * w]).all()
        assert (cur[m.ravel() == 3] == 3).all()


def test_ca_prefers_high_potential_and_neighbours():
    m = np.zeros((40, 40), np.int16)
    m[18:22, 18:22] = 1
    P = np.array([[.95, .05], [0, 1.0]])
    cells = np.arange(1600)
    run = lambda **k: next(ca.simulate(m.ravel(), cells, m.shape, P, 5, 0, [5], ca.CAParams(**k.pop("p", {})), np.ones((2, 2)), ca.DemandPlan(), **k))[0].reshape(m.shape)
    grown = run()
    yy, xx = np.nonzero(grown == 1)
    assert np.hypot(yy - 19.5, xx - 19.5).max() < 9      # tumbuh menempel kota lama
    pot = np.ones((1600, 2), np.float32) * .01
    pot.reshape(40, 40, 2)[:, 30:, 1] = 1
    far = run(potential=lambda c: pot, p={"neighbourhood_weight": 0.0})
    new = (far == 1) & (m == 0)
    assert new[:, 30:].sum() == new.sum() > 0


def test_ca_is_reproducible_and_seed_matters():
    _, m = _field()
    P = np.full((4, 4), .03)
    np.fill_diagonal(P, .91)
    f = lambda s: next(ca.simulate(m.ravel(), np.arange(m.size), m.shape, P, 5, 0, [5], ca.CAParams(alpha=.5, seed=s), np.ones((4, 4)), ca.DemandPlan()))[0]
    assert (f(1) == f(1)).all() and (f(1) != f(2)).any()


def test_fully_constrained_reports_shortfall():
    _, m = _field()
    P = np.full((4, 4), .03)
    np.fill_diagonal(P, .91)
    cur, rep = next(ca.simulate(m.ravel(), np.arange(m.size), m.shape, P, 5, 0, [5], ca.CAParams(), np.ones((4, 4)), ca.DemandPlan(), None, np.zeros((m.size, 4), np.float32)))
    assert (cur == m.ravel()).all() and rep.warnings


# ------------------------------------------------------------------ validasi
def test_validation_metrics_against_hand_values():
    ref = np.array([0] * 10)
    act = np.array([1, 1, 1, 2, 0, 0, 0, 0, 0, 0])
    sim = np.array([1, 1, 0, 1, 1, 0, 0, 0, 0, 0])
    f = va.figure_of_merit(ref, act, sim)
    assert (f["hits"], f["misses"], f["wrong_hits"], f["false_alarms"]) == (2, 1, 1, 1) and f["fom"] == pytest.approx(.4)
    a = va.agreement(va.confusion(act, sim, 3))
    assert a["oa"] == pytest.approx(.7) and a["qd"] == pytest.approx(.1) and a["ad"] == pytest.approx(.2)
    assert a["qd"] + a["ad"] == pytest.approx(1 - a["oa"])
    assert a["kappa"] == pytest.approx(a["klocation"] * a["khisto"])


def test_auc_and_kappa_match_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    y = rng.random(3000) < .2
    s = np.round(y * .4 + rng.random(3000), 2)
    assert va.roc_curve(y, s)[2] == pytest.approx(sk.roc_auc_score(y, s))
    a, b = rng.integers(0, 4, 500), rng.integers(0, 4, 500)
    b[:300] = a[:300]
    assert va.agreement(va.confusion(a, b, 4))["kappa"] == pytest.approx(sk.cohen_kappa_score(a, b))


def test_fuzzy_similarity_grows_with_window():
    ref = np.zeros((30, 30), int)
    act, sim = ref.copy(), ref.copy()
    act[10:14, 10:14] = 1
    sim[10:14, 12:16] = 1
    r = va.fuzzy_similarity(ref, act, sim, 2)
    v = [x["similarity"] for x in r]
    assert v[0] == pytest.approx(.5) and v == sorted(v) and v[2] == pytest.approx(1)


def test_cramers_v_and_vif():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 4, 5000)
    assert asc.cramers_v(a, a) == pytest.approx(1, abs=1e-6) and asc.cramers_v(a, rng.integers(0, 4, 5000)) < .03
    x = rng.standard_normal((5000, 2))
    X = np.c_[x, x[:, 0] + .1 * rng.standard_normal(5000)]
    v = asc.vif(X)
    assert v[0] > 50 and v[1] < 1.1
    assert np.isinf(asc.vif(np.c_[x, x[:, 0]])[0])


# ------------------------------------------------------------------ ML bawaan
@pytest.mark.parametrize("algo", ["rf", "mlp", "lr"])
def test_builtin_ml_close_to_sklearn(algo):
    pytest.importorskip("sklearn")
    f, _ = _field(120, 120, 3, 3)
    X = (f / f.std()).reshape(3, -1).T.astype(np.float32)
    rng = np.random.default_rng(0)
    z = np.c_[X[:, 0] * 2, X[:, 1] * 2 - X[:, 2], np.zeros(len(X))]
    y = (z + rng.gumbel(size=z.shape) * .5).argmax(1)
    out = {}
    for e in ("builtin", "sklearn"):
        p = ml_models.MLParams(algorithm=algo, engine=e, samples=6000, trees=40, epochs=60)
        m, r = ml_models.train(X, y, y, np.arange(len(y)), (120, 120), list("abc"), p, 3)
        assert r.engine == e and np.allclose(m.predict_proba(X).sum(1), 1, atol=1e-4)
        out[e] = np.mean([c["auc"] for c in r.cv])
    assert abs(out["builtin"] - out["sklearn"]) < .02


def test_ml_falls_back_when_sklearn_broken(monkeypatch):
    monkeypatch.setattr(ml_models, "sklearn_error", lambda: "TypeError: expected string")
    assert ml_models.resolve_engine(ml_models.MLParams("rf")) == "builtin"
    with pytest.raises(RuntimeError):
        ml_models.resolve_engine(ml_models.MLParams("histgb"))


# ------------------------------------------------------------------ skenario, lanskap
def test_scenarios_neutral_until_filled():
    for k in ("bau", "moderate", "optimistic", "pessimistic"):
        assert preset(k).is_neutral
    s = example_values(preset("optimistic"), 4, [3], [2])
    assert not s.is_neutral
    M = s.multiplier_matrix([1, 2, 3, 4])
    assert M[2, 3] == pytest.approx(.4) and M[1, 3] == pytest.approx(.1) and M[3, 1] == 1
    assert Scenario.from_dict(json.loads(json.dumps(s.to_dict()))).to_dict() == s.to_dict()
    with pytest.raises(ValueError):
        Scenario("x", demand_mode="target").demand_plan([1, 2], 900)


def test_conversion_matrix_is_binary():
    P = np.array([[.6, .3, .1], [.02, .9, .08], [0, .05, .95]])
    codes = [2, 4, 5]
    assert np.array_equal(conversion.apply_bans(P, codes, set()), P)
    cfg = conversion.to_config(codes, {(5, 4), (4, 2)})
    assert cfg == {"codes": codes, "E": [[1, 1, 1], [0, 1, 1], [1, 0, 1]]}
    ban = conversion.bans_from_config(json.loads(json.dumps(cfg)))
    assert ban == {(5, 4), (4, 2)} and conversion.bans(cfg) == [[4, 2], [5, 4]]
    assert np.allclose(conversion.apply_bans(P, codes, ban), [[.6, .3, .1], [0, .92, .08], [0, 0, 1]])
    ok = conversion.allowed_mask(codes, ban)
    assert ok[2, 0] and not ok[2, 1] and ok.trace() == 3
    assert conversion.bans_from_config({}) == set() == conversion.bans_from_config(None)
    # proyek v0.7: angka di antara 0 dan 1 dibaca sebagai boleh
    assert conversion.bans_from_config({"codes": codes, "E": [[1, 1, .5], [1, 1, 1], [0, 0, 1]]}) == {(5, 2), (5, 4)}
    # proyek v0.8-v0.9: hanya larangan yang dipertahankan
    old = {"codes": codes, "edits": [{"from": 4, "to": 5, "p": .2, "years": [2022, 2025]}, {"from": 5, "to": 4, "p": 0, "years": None}]}
    assert conversion.bans_from_config(old) == {(5, 4)} and conversion.dropped_edits(old) == 1 and conversion.dropped_edits(cfg) == 0
    assert np.allclose(conversion.scale_changes(P, .5), [[.8, .15, .05], [.01, .95, .04], [0, .025, .975]])


@pytest.mark.parametrize("method", ["stepwise", "roulette"])
def test_forbidden_change_never_happens(project, method):
    """Semua 1 = sama dengan matriks dari data; 0 menghentikan perubahan itu saja."""
    cfg, lg, res = project
    cfg.constraints, cfg.zoning, cfg.hazard, cfg.potential = [], {}, {}, "none"
    cfg.ca = {"method": method}
    cfg.target_year, cfg.step_years = 2025, 5              # satu langkah = satu periode analisis
    P, base = np.array(res.main_period()["P"]), np.array(res.areas_ha)[-1]

    def run(banned):
        cfg.elasticity = conversion.to_config(res.codes, banned)
        return simulation.run_simulation(cfg, res, lg)
    plain = run(set())
    assert np.allclose(plain["conversion"]["P"], P) and np.all(np.array(plain["conversion"]["E"]) == 1) and plain["scenarios"][0]["neutral"]
    assert np.allclose(plain["scenarios"][0]["areas_ha"][-1], base @ P, rtol=.01, atol=2)
    assert plain["scenarios"][0]["transition_ha"][2][3] > 0
    out = run({(3, 4)})
    Q = np.array(out["conversion"]["P"])
    assert Q[2, 3] == 0 and out["conversion"]["E"][2][3] == 0 and np.allclose(Q.sum(1), 1) and np.allclose(Q[1], P[1])
    assert out["scenarios"][0]["transition_ha"][2][3] == 0
    t = Path(out["run_dir"]) / "tables" / "conversion_matrix.csv"
    assert "Sawah,1,1,1,0" in t.read_text(encoding="utf-8-sig").replace(".0000", "")


def test_bans_change_the_model_signature(project):
    cfg, _, res = project
    cfg.elasticity = conversion.to_config(res.codes, {(4, 3)})
    sig = cfg.model_signature()
    cfg.elasticity = {"codes": res.codes, "edits": [{"from": 4, "to": 3, "p": 0, "years": None}, {"from": 3, "to": 4, "p": .9, "years": [2015, 2020]}]}
    assert cfg.model_signature() == sig                    # kalibrasi proyek v0.8-v0.9 tetap berlaku
    cfg.elasticity = conversion.to_config(res.codes, set())
    assert cfg.model_signature() != sig


def test_landscape_metrics_hand_example():
    a = np.zeros((10, 10), int)
    a[2:4, 2:4] = 1
    a[7, 7] = 1
    m = landscape.landscape_metrics(a, 2, 100, 100, ["a", "b"])
    assert m["area_ha"] == 100 and m["np"] == 3 and m["pd"] == pytest.approx(3)
    assert m["ed"] == pytest.approx((8 + 4) * 100 / 100)
    assert m["shdi"] == pytest.approx(-(.95 * np.log(.95) + .05 * np.log(.05)))


# ------------------------------------------------------------------ alur penuh
@pytest.fixture
def project(tmp_path, series, planning_layers):
    paths, _ = series
    cfg = ProjectConfig(name="Uji", output_dir=str(tmp_path / "out"), target_year=2030, step_years=5)
    for r, y in zip(("T0", "T1", "T2"), (2010, 2015, 2020)):
        cfg.set_input(r, paths[r], y)
    lg = Legend.from_codes([1, 2, 3, 4])
    for c, n in zip(lg.classes, ("Air", "Hutan", "Sawah", "Terbangun")):
        c.name = n
    cfg.legend = lg.to_dict()
    cfg.drivers = [
        {"name": "Jarak jalan", "kind": "distance", "path": planning_layers["roads"], "func": "linear_dec"},
        {"name": "Lereng", "kind": "slope", "path": planning_layers["dem"], "func": "sigmoid_dec"},
        {"name": "Jarak terbangun", "kind": "class_distance", "class_code": 4, "func": "jshaped_dec"},
        {"name": "Kepadatan terbangun", "kind": "class_density", "class_code": 4, "func": "linear_inc", "window": 9}]
    cfg.constraints = [{"name": "Hutan lindung", "path": planning_layers["protected"], "value": 0.0}]
    cfg.elasticity = {"codes": [1, 2, 3, 4], "E": [[1, 0, 0, 0], [0, 1, 1, 1], [0, 1, 1, 1], [0, 0, 0, 1]]}
    cfg.zoning = {"path": planning_layers["rtrw"], "field": "zona", "rules": {
        "Lindung": {"classes": [1, 2], "protected": True}, "Permukiman": {"classes": [1, 3, 4], "protected": False}, "Pertanian": {"classes": [1, 3], "protected": False}}}
    cfg.hazard = {"path": planning_layers["krb"], "field": "kelas", "classes": ["KRB III"]}
    return cfg, lg, run_change_analysis(cfg, lg)


@pytest.mark.parametrize("potential", ["none", "mce", "ml"])
def test_calibration_temporal(project, potential):
    cfg, lg, res = project
    cfg.constraints = []
    cfg.potential = potential
    cfg.ml = {"algorithm": "rf", "engine": "builtin", "trees": 20, "samples": 4000}
    if potential == "mce":
        cfg.weights = simulation.suggest_mce_weights(cfg, res, lg)
        assert cfg.weights["Jarak terbangun"]["4"] > 0
    out = simulation.run_calibration(cfg, res, lg, grid={"window": [3, 5], "neighbourhood_weight": [0.9]} if potential == "none" else None)
    m = out["metrics"]
    assert out["design"] == "temporal" and out["from_year"] == 2015 and out["to_year"] == 2020
    assert m["fom"] > .4 and m["oa"] > .85 and m["auc"] > (.9 if potential != "none" else .7)
    if potential == "none":
        assert len(out["trials"]) == 2
    s = simulation.load_summary(out["run_dir"])
    assert s["passed"] == out["passed"] and all(Path(c).exists() for c in s["charts"] + s["tables"] + list(s["maps"].values()))
    assert len(s["charts"]) >= 8


def test_calibration_holdout_when_only_two_maps(project):
    cfg, lg, _ = project
    cfg.set_input("T0", "", 0)
    cfg.constraints = []
    res = run_change_analysis(cfg, lg)
    out = simulation.run_calibration(cfg, res, lg)
    assert out["design"] == "holdout" and .15 < out["test_share"] < .45 and out["metrics"]["fom"] > .3


def test_simulation_all_scenarios(project):
    cfg, lg, res = project
    cfg.potential = "ml"
    cfg.ml = {"algorithm": "lr", "engine": "builtin", "samples": 4000}
    cfg.standalone_ml = True
    cfg.monte_carlo = {"runs": 3, "alpha": 0.5}
    pes = example_values(preset("pessimistic"), 4, [3], [2]).to_dict()
    opt = example_values(preset("optimistic"), 4, [3], [2]).to_dict()
    hyb = Scenario("Target kota", demand_mode="hybrid", targets_ha={4: 900.0}).to_dict()
    cfg.scenarios = [preset("bau").to_dict(), opt, pes, hyb, {**preset("moderate").to_dict(), "run": False}]
    out = simulation.run_simulation(cfg, res, lg)
    by = {s["scenario"]["key"]: s for s in out["scenarios"]}
    assert len(out["scenarios"]) == 4 and out["years"] == [2025, 2030]
    built = {k: s["areas_ha"][-1][3] for k, s in by.items()}
    assert built["pessimistic"] > built["bau"] > built["optimistic"] > res.areas_ha[-1][3]
    assert built["custom"] == pytest.approx(900, abs=1)
    # hutan lindung utuh pada BAU, dilepas pada pesimis (sesuai isian contoh)
    t2 = read_raster(res.harmonized["T2"])
    bau = read_raster(by["bau"]["maps"]["2030"])
    m = t2.array[:, :60] != t2.nodata
    assert (bau.array[:, :60][m] == t2.array[:, :60][m]).all()
    # total luas terjaga, optimis lebih sesuai RTRW
    assert np.allclose([sum(a) for s in out["scenarios"] for a in s["areas_ha"]], sum(res.areas_ha[-1]))
    assert by["optimistic"]["planning"]["new_deviation_ha"] < by["bau"]["planning"]["new_deviation_ha"]
    prot = {k: next(z for z in s["planning"]["zones"] if z["protected"]) for k, s in by.items()}
    assert prot["bau"]["built_end_ha"] == prot["bau"]["built_start_ha"] < prot["pessimistic"]["built_end_ha"]
    assert by["pessimistic"]["planning"]["hazard"]["new_built_ha"] >= 0
    assert 0 < by["bau"]["monte_carlo"]["mean_agreement"] <= 1
    assert out["standalone"]["years"] == [2025, 2030]
    for s in out["scenarios"]:
        assert Path(s["gif"]).stat().st_size > 1000
    assert all(Path(c).exists() for c in out["charts"] + out["tables"])


def test_missing_driver_and_weight_messages(project):
    cfg, lg, res = project
    cfg.potential = "mce"
    with pytest.raises(ValueError, match="weight table"):
        simulation.run_calibration(cfg, res, lg)
    cfg.drivers = []
    with pytest.raises(ValueError, match="No driving factors"):
        simulation.run_calibration(cfg, res, lg)


# ------------------------------------------------------------------ animasi
def test_animation_formats_delay_and_loop(project, tmp_path):
    from PIL import Image

    from gdrc_landuse_sim.core import animation as an
    from gdrc_landuse_sim.core.legend import hex_to_rgb
    cfg, lg, res = project
    cfg.constraints, cfg.zoning, cfg.hazard, cfg.potential = [], {}, {}, "none"
    cfg.target_year, cfg.step_years = 2030, 5
    sim = simulation.run_simulation(cfg, res, lg)
    src = an.load_source(sim["run_dir"])
    fr = src.sets[0].frames
    assert [(f.year, f.kind) for f in fr] == [(2010, "data"), (2015, "data"), (2020, "data"), (2025, "prediction"), (2030, "prediction")]
    assert [f.year for f in an.load_source(res.run_dir).sets[0].frames] == [2010, 2015, 2020]
    for i, f in enumerate(fr):
        f.delay = 50 + 10 * i

    def info(path):
        im, d = Image.open(path), []
        for k in range(im.n_frames):
            im.seek(k)
            im.load()
            d.append(round(im.info["duration"]))
        return im, d
    # GIF: berkas menyimpan jumlah pengulangan setelah putaran pertama; APNG dan WebP menyimpan jumlah putar
    for fmt, loops, stored in (("gif", 0, 0), ("gif", 1, None), ("gif", 3, 2), ("apng", 0, 0), ("apng", 3, 3), ("webp", 3, 3)):
        if fmt not in an.available_formats():
            continue
        out, = an.create(src, "BAU", fr, tmp_path / f"{fmt}{loops}.x", fmt, loops, width=600)
        im, d = info(out)
        assert d == [500, 600, 700, 800, 900] and im.info.get("loop") == stored and im.size[0] == 600 and Path(out).suffix == an.EXTENSIONS[fmt]
    # tahun terpilih saja, dengan transisi; tidak ada transisi dari akhir ke awal
    out, = an.create(src, "BAU", [fr[0], fr[4]], tmp_path / "fade.gif", "gif", fade=3, width=600)
    assert info(out)[1] == [500, 50, 50, 50, 900]
    im = Image.open(out)
    rgb = np.asarray(im.convert("RGB")).reshape(-1, 3)
    for c in lg.classes:                                     # warna kelas dan latar tidak bergeser
        assert (rgb == hex_to_rgb(c.color)).all(1).sum() > 100
    assert (rgb[0] == 255).all()
    files = an.create(src, "BAU", fr[1:4], tmp_path / "seri.png", "png", width=600)
    assert [Path(f).name for f in files] == ["seri_2015.png", "seri_2020.png", "seri_2025.png"] and Path(files[0]).parent.name == "seri"
    sheet, = an.create(src, "BAU", fr, tmp_path / "lembar.png", "sheet", width=1000)
    assert Image.open(sheet).size[0] == 1000 and not list(tmp_path.glob("**/*.part*"))
    with pytest.raises(ValueError, match="two years"):
        an.create(src, "BAU", fr[:1], tmp_path / "x.gif")
    with pytest.raises(ValueError, match="too large"):
        an.write_animation(files, [10] * 3, tmp_path / "x.gif", fade=2000)


def test_animation_added_map_and_moved_folder(project, tmp_path):
    from conftest import make_raster
    from gdrc_landuse_sim.core import animation as an
    cfg, lg, res = project
    assert an.guess_year("jatisrono_ESRI_LULC_Area_2023_tif.tif") == 2023 and an.guess_year("peta_20231.tif") is None
    src = an.load_source(res.run_dir)
    g = src.sets[0].frames[0]
    raw = read_raster(g.path).array
    extra = an.Frame(2013, make_raster(tmp_path / "peta_2013.tif", np.where(raw > 4, 255, raw).astype(np.uint8), nodata=255), "added")
    rd = an._Reader(src)
    assert np.array_equal(rd.read(extra), rd.read(g))
    far = an.Frame(2014, make_raster(tmp_path / "jauh.tif", raw.astype(np.uint8), origin=(100000.0, 9000000.0)), "added")
    with pytest.raises(ValueError, match="does not overlap"):
        rd.read(far)
    # folder hasil dipindahkan setelah proses selesai
    new = tmp_path / "pindah" / Path(res.run_dir).name
    new.parent.mkdir()
    Path(res.run_dir).rename(new)
    assert len(an.create(an.load_source(str(new)), "x", an.load_source(str(new)).sets[0].frames, tmp_path / "p.gif", width=600)) == 1
