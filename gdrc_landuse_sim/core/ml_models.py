"""Machine learning untuk peta potensi perubahan (Mode A) dan prediksi langsung (Mode B).

Mesin 'auto' memakai scikit-learn/XGBoost bila dapat dimuat, selain itu pembelajar bawaan (ml_numpy).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Callable, Optional, Sequence

import numpy as np

from .ml_numpy import ForestNumpy, LogisticNumpy, MLPNumpy
from .text import tx

ALGORITHMS = ("rf", "mlp", "lr", "histgb", "xgb")
BUILTIN = {"rf", "mlp", "lr"}


def algorithm_label(key: str) -> str:
    return {"rf": "Random Forest", "mlp": tx("Jaringan saraf (MLP/ANN)", "Neural network (MLP/ANN)"),
            "lr": tx("Regresi logistik multinomial", "Multinomial logistic regression"),
            "histgb": "Histogram Gradient Boosting", "xgb": "XGBoost"}[key]


@lru_cache(maxsize=1)
def sklearn_error() -> str:
    """'' bila scikit-learn dapat dipakai, selain itu pesan galatnya."""
    try:
        import sklearn.ensemble  # noqa: F401
        import sklearn.linear_model  # noqa: F401
        import sklearn.neural_network  # noqa: F401
        return ""
    except Exception as exc:  # pustaka rusak dapat memunculkan galat apa pun
        return f"{type(exc).__name__}: {exc}"


@lru_cache(maxsize=1)
def xgboost_error() -> str:
    try:
        import xgboost  # noqa: F401
        return ""
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


@dataclass
class MLParams:
    algorithm: str = "rf"
    engine: str = "auto"            # auto | builtin | sklearn
    target: str = "occurrence"      # occurrence (T2, gaya FLUS) | expansion (sel yang berubah, gaya PLUS/LEAS)
    samples: int = 20000
    trees: int = 100
    max_depth: int = 14
    hidden: int = 32
    epochs: int = 120
    folds: int = 5
    blocks: int = 8                 # blok spasial per sisi untuk CV
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "MLParams":
        return cls(**{k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__})


def resolve_engine(p: MLParams) -> str:
    """Pustaka yang akan dipakai: 'sklearn', 'xgboost', atau 'builtin'."""
    if p.algorithm not in ALGORITHMS:
        raise ValueError(tx(f"Algoritma tidak dikenal: {p.algorithm}", f"Unknown algorithm: {p.algorithm}"))
    if p.algorithm == "xgb":
        err = xgboost_error()
        if err:
            raise RuntimeError(tx(f"XGBoost tidak dapat dimuat ({err}). Pilih algoritma lain.", f"XGBoost cannot be loaded ({err}). Choose another algorithm."))
        return "xgboost"
    if p.engine == "builtin" and p.algorithm in BUILTIN:
        return "builtin"
    err = sklearn_error()
    if not err:
        return "sklearn"
    if p.algorithm in BUILTIN and p.engine != "sklearn":
        return "builtin"
    raise RuntimeError(tx(f"scikit-learn tidak dapat dimuat ({err}). Pakai Random Forest, MLP, atau regresi logistik dengan mesin bawaan.",
                          f"scikit-learn cannot be loaded ({err}). Use Random Forest, MLP or logistic regression with the built-in engine."))


class Classifier:
    """Pembungkus seragam: standardisasi, pelatihan, peluang untuk SEMUA kelas legenda."""

    def __init__(self, params: MLParams, n_classes: int) -> None:
        self.p, self.n = params, n_classes
        self.engine = resolve_engine(params)

    def fit(self, X: np.ndarray, y: np.ndarray, cancel: Callable[[], bool] = lambda: False) -> "Classifier":
        self.classes = np.unique(y)
        if self.classes.size < 2:
            raise ValueError(tx("Data latih hanya memuat satu kelas.", "The training data contains only one class."))
        self.mu, self.sd = X.mean(0), X.std(0)
        self.sd[self.sd < 1e-9] = 1.0
        Z = ((X - self.mu) / self.sd).astype(np.float32)
        yy = np.searchsorted(self.classes, y)
        p, k = self.p, self.classes.size
        if self.engine == "builtin":
            m = {"rf": lambda: ForestNumpy(p.trees, p.max_depth, seed=p.seed),
                 "mlp": lambda: MLPNumpy(p.hidden, p.epochs, seed=p.seed),
                 "lr": lambda: LogisticNumpy(seed=p.seed)}[p.algorithm]()
            self.model = m.fit(Z, yy, k, cancel)
        elif self.engine == "xgboost":
            import xgboost as xgb
            self.model = xgb.XGBClassifier(n_estimators=p.trees, max_depth=min(p.max_depth, 8), learning_rate=0.1,
                                           subsample=0.8, colsample_bytree=0.8, tree_method="hist", random_state=p.seed)
            self.model.fit(Z, yy)
        else:
            from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
            from sklearn.linear_model import LogisticRegression
            from sklearn.neural_network import MLPClassifier
            self.model = {
                "rf": lambda: RandomForestClassifier(p.trees, max_depth=p.max_depth, min_samples_leaf=3, n_jobs=-1, random_state=p.seed),
                "mlp": lambda: MLPClassifier((p.hidden,), max_iter=p.epochs, early_stopping=True, random_state=p.seed),
                "lr": lambda: LogisticRegression(max_iter=500),
                "histgb": lambda: HistGradientBoostingClassifier(max_iter=p.trees, random_state=p.seed),
            }[p.algorithm]()
            self.model.fit(Z, yy)
        return self

    def predict_proba(self, X: np.ndarray, chunk: int = 400_000,
                      cancel: Callable[[], bool] = lambda: False) -> np.ndarray:
        out = np.zeros((X.shape[0], self.n), dtype=np.float32)
        for s in range(0, X.shape[0], chunk):
            if cancel():
                from .ca_engine import SimulationCanceled
                raise SimulationCanceled()
            Z = ((X[s:s + chunk] - self.mu) / self.sd).astype(np.float32)
            out[s:s + chunk][:, self.classes] = self.model.predict_proba(Z)
        return out


def training_labels(idx_from: np.ndarray, idx_to: np.ndarray, target: str) -> tuple[np.ndarray, np.ndarray]:
    """(posisi sel kandidat, label). 'expansion' hanya memakai sel yang berubah."""
    if target == "expansion":
        cand = np.flatnonzero(idx_from != idx_to)
        if cand.size < 200:
            raise ValueError(tx("Sel yang berubah kurang dari 200; pakai target 'occurrence'.", "Fewer than 200 changed cells; use the 'occurrence' target."))
    else:
        cand = np.arange(idx_to.size)
    return cand, idx_to[cand]


def stratified_sample(y: np.ndarray, n: int, seed: int, min_per_class: int = 200) -> np.ndarray:
    """Sampel proporsional dengan jumlah minimum per kelas."""
    rng = np.random.default_rng(seed)
    if y.size <= n:
        return np.arange(y.size)
    out = []
    cls, cnt = np.unique(y, return_counts=True)
    for c, m in zip(cls, cnt):
        take = int(min(m, max(min_per_class, round(n * m / y.size))))
        out.append(rng.choice(np.flatnonzero(y == c), take, replace=False))
    return np.sort(np.concatenate(out))


def spatial_blocks(cells: np.ndarray, shape: tuple[int, int], blocks: int) -> np.ndarray:
    """Nomor blok spasial tiap sel (blocks x blocks), agar data latih dan uji terpisah ruang."""
    r, c = np.divmod(cells, shape[1])
    return (r * blocks // shape[0]) * blocks + (c * blocks // shape[1])


def fold_of_blocks(block: np.ndarray, folds: int, seed: int) -> np.ndarray:
    ids = np.unique(block)
    perm = np.random.default_rng(seed).permutation(ids.size)
    lut = np.zeros(int(ids.max()) + 1, dtype=np.int64)
    lut[ids[perm]] = np.arange(ids.size) % folds
    return lut[block]


@dataclass
class TrainReport:
    engine: str
    algorithm: str
    n_samples: int
    cv: list
    importance: list
    train_mcfadden: float

    def to_dict(self) -> dict:
        return asdict(self)


def train(X: np.ndarray, idx_from: np.ndarray, idx_to: np.ndarray, cells: np.ndarray, shape: tuple[int, int],
          names: Sequence[str], params: MLParams, n_classes: int, eligible: Optional[np.ndarray] = None,
          progress: Optional[Callable[[float, str], None]] = None,
          cancel: Callable[[], bool] = lambda: False) -> tuple[Classifier, TrainReport]:
    """Latih model akhir, dengan CV blok spasial dan permutation importance.

    ``eligible``: mask sel yang boleh dipakai melatih (mis. blok latih pada validasi hold-out).
    """
    from .validation import mcfadden, roc_curve

    say = progress or (lambda f, m: None)
    cand, y = training_labels(idx_from, idx_to, params.target)
    if eligible is not None:
        keep = eligible[cand]
        cand, y = cand[keep], y[keep]
    s = stratified_sample(y, params.samples, params.seed)
    cand, y = cand[s], y[s].astype(np.int64)
    Xs = X[cand]
    fold = fold_of_blocks(spatial_blocks(cells[cand], shape, params.blocks), params.folds, params.seed)
    cv = []
    oof = np.full((y.size, n_classes), np.nan, dtype=np.float32)
    for f in range(params.folds):
        if cancel():
            break
        te = fold == f
        if te.sum() < 20 or np.unique(y[~te]).size < 2:
            continue
        say(0.7 * f / params.folds, tx(f"Validasi silang spasial {f + 1}/{params.folds}", f"Spatial cross-validation {f + 1}/{params.folds}"))
        pr = Classifier(params, n_classes).fit(Xs[~te], y[~te], cancel).predict_proba(Xs[te])
        oof[te] = pr
        aucs = [roc_curve(y[te] == k, pr[:, k])[2] for k in range(n_classes) if 10 <= (y[te] == k).sum() < te.sum()]
        cv.append({"fold": f + 1, "n": int(te.sum()), "accuracy": float((pr.argmax(1) == y[te]).mean()),
                   "auc": float(np.nanmean(aucs)) if aucs else float("nan"), "mcfadden": mcfadden(y[te], pr)})
    say(0.75, tx("Melatih model akhir", "Training the final model"))
    model = Classifier(params, n_classes).fit(Xs, y, cancel)
    # permutation importance pada fold terakhir yang valid: model terpisah dari data uji
    imp = []
    te = fold == (cv[-1]["fold"] - 1) if cv else np.ones(y.size, dtype=bool)
    ref = Classifier(params, n_classes).fit(Xs[~te], y[~te], cancel) if cv else model
    Xt, yt = Xs[te][:5000], y[te][:5000]

    def logloss(A):
        p = ref.predict_proba(A)
        return -float(np.log(np.clip(p[np.arange(yt.size), yt], 1e-6, 1)).mean())
    base = logloss(Xt)
    rng = np.random.default_rng(params.seed)
    for j, nm in enumerate(names):
        if cancel():
            break
        say(0.8 + 0.2 * j / max(len(names), 1), tx(f"Kepentingan faktor {nm}", f"Importance of factor {nm}"))
        ds = []
        for _ in range(5):
            A = Xt.copy()
            A[:, j] = rng.permutation(A[:, j])
            ds.append(logloss(A) - base)
        imp.append({"name": nm, "mean": float(np.mean(ds)), "std": float(np.std(ds))})
    return model, TrainReport(model.engine, params.algorithm, int(y.size), cv, imp, mcfadden(y, model.predict_proba(Xs)))
