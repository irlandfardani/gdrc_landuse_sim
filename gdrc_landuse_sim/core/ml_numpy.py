"""Pembelajar bawaan plugin yang hanya memakai numpy.

Dipakai bila scikit-learn tidak dapat dimuat di Python QGIS, sehingga mode ML tetap berjalan.
Antarmukanya sama: fit(X, y, n_classes) dan predict_proba(X). Y berupa indeks 0..K-1.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional

import numpy as np


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    np.exp(z, out=z)
    z /= z.sum(1, keepdims=True)
    return z


class LogisticNumpy:
    """Regresi logistik multinomial, penalti L2, dioptimalkan L-BFGS (scipy) atau Adam."""

    def __init__(self, C: float = 1.0, max_iter: int = 200, seed: int = 0) -> None:
        self.C, self.max_iter, self.seed = C, max_iter, seed

    def fit(self, X, y, n_classes, cancel: Callable[[], bool] = lambda: False):
        n, d = X.shape
        X1 = np.c_[X.astype(np.float64), np.ones(n)]
        Y = np.zeros((n, n_classes))
        Y[np.arange(n), y] = 1
        lam = 1.0 / (self.C * n)

        def loss(w):
            W = w.reshape(d + 1, n_classes)
            P = _softmax(X1 @ W)
            f = -np.log(np.clip(P[np.arange(n), y], 1e-12, 1)).mean() + lam / 2 * (W[:-1] ** 2).sum()
            G = X1.T @ (P - Y) / n
            G[:-1] += lam * W[:-1]
            return f, G.ravel()

        w = np.zeros((d + 1) * n_classes)
        try:
            from scipy.optimize import minimize
            w = minimize(loss, w, jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter}).x
        except ImportError:
            m = v = np.zeros_like(w)
            for t in range(1, self.max_iter * 3 + 1):
                _, g = loss(w)
                m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
                w = w - 0.05 * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        self.W = w.reshape(d + 1, n_classes).astype(np.float32)
        return self

    def predict_proba(self, X):
        return _softmax(X.astype(np.float32) @ self.W[:-1] + self.W[-1])


class MLPNumpy:
    """Jaringan saraf satu lapis tersembunyi (ReLU), Adam, early stopping. Setara ANN pada FLUS."""

    def __init__(self, hidden: int = 32, epochs: int = 120, batch: int = 256, lr: float = 2e-3, l2: float = 1e-4,
                 patience: int = 12, seed: int = 0) -> None:
        self.hidden, self.epochs, self.batch, self.lr = hidden, epochs, batch, lr
        self.l2, self.patience, self.seed = l2, patience, seed

    def fit(self, X, y, n_classes, cancel: Callable[[], bool] = lambda: False):
        rng = np.random.default_rng(self.seed)
        X = X.astype(np.float32)
        perm = rng.permutation(X.shape[0])
        nv = max(1, int(0.1 * X.shape[0]))
        va, tr = perm[:nv], perm[nv:]
        d, h = X.shape[1], self.hidden
        th = [rng.normal(0, np.sqrt(2 / d), (d, h)).astype(np.float32), np.zeros(h, np.float32),
              rng.normal(0, np.sqrt(2 / h), (h, n_classes)).astype(np.float32), np.zeros(n_classes, np.float32)]
        m = [np.zeros_like(p) for p in th]
        v = [np.zeros_like(p) for p in th]
        best, best_th, wait, t = np.inf, [p.copy() for p in th], 0, 0
        for _ in range(self.epochs):
            if cancel():
                break
            order = rng.permutation(tr)
            for s in range(0, order.size, self.batch):
                b = order[s:s + self.batch]
                xb = X[b]
                H = np.maximum(xb @ th[0] + th[1], 0)
                P = _softmax(H @ th[2] + th[3])
                P[np.arange(b.size), y[b]] -= 1
                P /= b.size
                g3 = P.sum(0)
                g2 = H.T @ P + self.l2 * th[2]
                back = (P @ th[2].T) * (H > 0)
                g1, g0 = back.sum(0), xb.T @ back + self.l2 * th[0]
                t += 1
                for i, g in enumerate((g0, g1, g2, g3)):
                    m[i] = 0.9 * m[i] + 0.1 * g
                    v[i] = 0.999 * v[i] + 0.001 * g * g
                    th[i] = th[i] - self.lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
            P = _softmax(np.maximum(X[va] @ th[0] + th[1], 0) @ th[2] + th[3])
            loss = -float(np.log(np.clip(P[np.arange(nv), y[va]], 1e-9, 1)).mean())
            if loss < best - 1e-4:
                best, best_th, wait = loss, [p.copy() for p in th], 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.th = best_th
        return self

    def predict_proba(self, X):
        a, b, c, d = self.th
        return _softmax(np.maximum(X.astype(np.float32) @ a + b, 0) @ c + d)


class ForestNumpy:
    """Random Forest berbasis histogram (Breiman, 2001), Gini, pemilihan fitur acak per simpul.

    Pohon ditumbuhkan per tingkat sehingga setiap tingkat dihitung sekaligus dengan bincount.
    """

    def __init__(self, trees: int = 100, max_depth: int = 14, min_leaf: int = 3, bins: int = 64,
                 max_features: Optional[int] = None, seed: int = 0) -> None:
        self.trees, self.max_depth, self.min_leaf = trees, max_depth, min_leaf
        self.bins, self.max_features, self.seed = bins, max_features, seed

    def _bin(self, X):
        out = np.empty(X.shape, dtype=np.uint8)
        for j, q in enumerate(self.edges):
            out[:, j] = np.searchsorted(q, X[:, j], side="right")
        return out

    def fit(self, X, y, n_classes, cancel: Callable[[], bool] = lambda: False):
        n, d = X.shape
        self.K = n_classes
        qs = np.linspace(0, 1, self.bins + 1)[1:-1]
        self.edges = [np.unique(np.quantile(X[:, j], qs)).astype(np.float32) for j in range(d)]
        B = self._bin(X)
        rng = np.random.default_rng(self.seed)
        mf = self.max_features or max(1, int(np.sqrt(d)))
        self.forest = []
        self.gain = np.zeros(d)
        for _ in range(self.trees):
            if cancel():
                break
            s = rng.integers(0, n, n)
            self.forest.append(self._tree(B[s], y[s], rng, mf))
        self._flatten()
        g = self.gain.sum()
        self.feature_importances_ = self.gain / g if g else self.gain
        return self

    def _tree(self, B, y, rng, mf):
        n, d = B.shape
        K, nb = self.K, self.bins
        feat, thr, left, right, val = [-1], [0], [-1], [-1], [None]
        node = np.zeros(n, dtype=np.int64)      # posisi simpul aktif pada tingkat ini
        level = np.array([0])
        rows = np.arange(n)
        val[0] = np.bincount(y, minlength=K) / n
        for depth in range(self.max_depth):
            m = level.size
            # subset fitur acak untuk tiap simpul
            pickf = np.argsort(rng.random((m, d)), axis=1)[:, :mf]
            best_g = np.full(m, 1e-9)
            best_f = np.full(m, -1)
            best_t = np.zeros(m, dtype=np.int64)
            yb = y[rows]
            tot = np.bincount(node * K + yb, minlength=m * K).reshape(m, K).astype(np.float64)
            cnt = tot.sum(1)
            parent = (tot ** 2).sum(1) / np.maximum(cnt, 1)
            for c in range(mf):
                f = pickf[:, c]
                b = B[rows, f[node]].astype(np.int64)
                H = np.bincount((node * nb + b) * K + yb, minlength=m * nb * K).reshape(m, nb, K)
                L = H.cumsum(1)[:, :-1].astype(np.float64)
                nl = L.sum(2)
                nr = cnt[:, None] - nl
                R = tot[:, None, :] - L
                score = (L ** 2).sum(2) / np.maximum(nl, 1) + (R ** 2).sum(2) / np.maximum(nr, 1)
                score[(nl < self.min_leaf) | (nr < self.min_leaf)] = -1
                bt = score.argmax(1)
                g = score[np.arange(m), bt] - parent
                up = g > best_g
                best_g[up], best_f[up], best_t[up] = g[up], f[up], bt[up]
            split = best_f >= 0
            if not split.any():
                break
            np.add.at(self.gain, best_f[split], best_g[split])
            child = np.full((m, 2), -1)
            new_level = []
            for q in np.flatnonzero(split):
                gid = level[q]
                feat[gid], thr[gid] = int(best_f[q]), int(best_t[q])
                left[gid], right[gid] = len(feat), len(feat) + 1
                child[q] = [len(new_level), len(new_level) + 1]
                new_level += [len(feat), len(feat) + 1]
                feat += [-1, -1]
                thr += [0, 0]
                left += [-1, -1]
                right += [-1, -1]
                val += [None, None]
            keep = split[node]
            rows, node = rows[keep], node[keep]
            go = (B[rows, best_f[node]] > best_t[node]).astype(np.int64)
            node = child[node, go]
            cn = np.bincount(node * K + y[rows], minlength=len(new_level) * K).reshape(-1, K).astype(np.float64)
            cn /= np.maximum(cn.sum(1, keepdims=True), 1)
            for q, gid in enumerate(new_level):
                val[gid] = cn[q]
            level = np.array(new_level)
        return (np.array(feat, np.int32), np.array(thr, np.int32), np.array(left, np.int32),
                np.array(right, np.int32), np.array(val, np.float32))

    def _flatten(self):
        flat = []
        for feat, thr, left, right, val in self.forest:
            me = np.arange(feat.size)
            leaf = feat < 0
            child = np.empty(2 * feat.size, dtype=np.intp)
            child[0::2] = np.where(leaf, me, left)
            child[1::2] = np.where(leaf, me, right)
            flat.append((np.where(leaf, 0, feat).astype(np.intp), thr.astype(np.uint8), child, val, self._depth(left, right)))
        self.flat = flat

    def predict_proba(self, X, chunk: int = 8192):
        """Potongan kecil agar data tetap di cache prosesor. Daun menunjuk ke dirinya sendiri."""
        out = np.zeros((X.shape[0], self.K), dtype=np.float32)
        d = X.shape[1]

        def run(s):
            B = self._bin(X[s:s + chunk]).ravel()
            m = B.size // d
            off = np.arange(m, dtype=np.intp) * d
            acc = np.zeros((m, self.K), dtype=np.float32)
            for feat, thr, child, val, depth in self.flat:
                pos = np.zeros(m, dtype=np.intp)
                for _ in range(depth):
                    go = B.take(off + feat.take(pos)) > thr.take(pos)
                    pos = child.take(2 * pos + go)
                acc += val.take(pos, axis=0)
            out[s:s + chunk] = acc

        starts = range(0, X.shape[0], chunk)
        workers = min(8, os.cpu_count() or 1)
        if len(starts) > 4 and workers > 1:      # numpy melepas GIL pada operasi larik
            with ThreadPoolExecutor(workers) as ex:
                list(ex.map(run, starts))
        else:
            for s in starts:
                run(s)
        return out / max(len(self.forest), 1)

    @staticmethod
    def _depth(left, right):
        dep = np.zeros(left.size, dtype=np.int32)
        for i in range(left.size):          # anak selalu bernomor lebih besar daripada induk
            if left[i] >= 0:
                dep[left[i]] = dep[right[i]] = dep[i] + 1
        return int(dep.max()) if dep.size else 0
