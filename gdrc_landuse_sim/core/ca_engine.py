"""Mesin Cellular Automata: alokasi perubahan tutupan lahan ke peta.

Potensi total sel x untuk kelas k (spesifikasi 4.1):

    TP = P_k(x) . Omega_k(x) . E[i,k] . C_k(x) . W_k(x) . R

E[i,k] adalah izin konversi: 0 dilarang, 1 boleh. Besarnya peluang i -> k ada di matriks transisi, yang
menentukan kuantitas; mengalikannya lagi di TP tidak mengubah peringkat sel pada mode ``stepwise``.

Dua mode alokasi:
* ``stepwise`` : kuantitas tiap pasangan (i -> k) dibagi ke beberapa iterasi, sel diurutkan menurut
  TP, dan konflik antarkelas diselesaikan menurut peringkat, mengikuti gagasan MOLA
  (Eastman et al., 1995). Deterministik bila alpha = 0.
* ``roulette`` : pemilihan acak berbobot TP dengan inersia adaptif per kelas (Liu et al., 2017, FLUS).
Gangguan stokastik R = 1 + (-ln g)^alpha mengikuti White & Engelen (1993).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable, Iterator, Optional, Sequence

import numpy as np

from . import demand as dm
from .spatial import neighbourhood_share
from .text import tx


class SimulationCanceled(Exception):
    pass


@dataclass
class CAParams:
    method: str = "stepwise"            # stepwise | roulette
    window: int = 5
    shape: str = "moore"                # moore | vonneumann
    neighbourhood_weight: float = 0.9   # w: Omega' = w.Omega + (1 - w)
    iterations: int = 10                # stepwise: jumlah pembagian; roulette: iterasi maksimum x10
    alpha: float = 0.0                  # 0 = tanpa gangguan acak
    sample_share: float = 0.1           # roulette: proporsi sel yang dicoba per iterasi
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "CAParams":
        return cls(**{k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__})

    def check(self) -> None:
        if self.method not in ("stepwise", "roulette"):
            raise ValueError(tx(f"Metode alokasi tidak dikenal: {self.method}", f"Unknown allocation method: {self.method}"))
        if self.window < 3 or self.window % 2 == 0:
            raise ValueError(tx("Ukuran filter harus ganjil dan >= 3.", "Filter size must be odd and >= 3."))
        if not 0 <= self.neighbourhood_weight <= 1:
            raise ValueError(tx("Bobot ketetanggaan harus 0-1.", "Neighbourhood weight must be 0-1."))
        if self.iterations < 1 or self.alpha < 0:
            raise ValueError(tx("Iterasi harus >= 1 dan alpha >= 0.", "Iterations must be >= 1 and alpha >= 0."))


@dataclass
class StepReport:
    year: int
    demand: np.ndarray            # sel per kelas yang diminta
    allocated: np.ndarray         # sel per kelas yang tercapai
    requested_matrix: np.ndarray
    changed_matrix: np.ndarray
    iterations: int = 0
    warnings: list = field(default_factory=list)

    @property
    def shortfall(self) -> np.ndarray:
        return self.demand - self.allocated

    @property
    def max_relative_gap(self) -> float:
        d = np.maximum(self.demand, 1)
        return float(np.abs(self.shortfall / d).max()) if self.demand.size else 0.0


def _noise(rng: np.random.Generator, n: int, alpha: float) -> Optional[np.ndarray]:
    if alpha <= 0:
        return None
    g = rng.random(n, dtype=np.float32)
    np.clip(g, 1e-7, 1.0, out=g)
    return 1.0 + (-np.log(g)) ** np.float32(alpha)


class CAEngine:
    """Satu langkah waktu CA pada larik 1D sel valid."""

    def __init__(self, shape: tuple[int, int], cells: np.ndarray, n_classes: int, params: CAParams,
                 E: np.ndarray, C: Optional[np.ndarray] = None) -> None:
        params.check()
        self.shape = shape
        self.cells = cells
        self.n = n_classes
        self.p = params
        self.E = np.asarray(E, dtype=np.float32)
        self.C = C
        self.rng = np.random.default_rng(params.seed)

    def omega(self, cur: np.ndarray, k: int) -> np.ndarray:
        """Omega' kelas k untuk semua sel valid."""
        m = np.zeros(self.shape[0] * self.shape[1], dtype=bool)
        m[self.cells[cur == k]] = True
        w = np.float32(self.p.neighbourhood_weight)
        s = neighbourhood_share(m.reshape(self.shape), self.p.window, self.p.shape).ravel()[self.cells]
        return w * s + (1 - w)

    # --------------------------------------------------------------- stepwise
    def _stepwise(self, cur0: np.ndarray, D: np.ndarray, Pot: Optional[np.ndarray], W: Optional[np.ndarray],
                  cancel: Callable[[], bool]) -> tuple[np.ndarray, int]:
        n, it = self.n, self.p.iterations
        cur = cur0.copy()
        changed = np.zeros(cur.size, dtype=bool)
        done = np.zeros((n, n), dtype=np.int64)
        off = ~np.eye(n, dtype=bool)
        want = np.where(off, D, 0)
        used = 0
        for j in range(1, it + 1):
            quota = np.rint(want * (j / it)).astype(np.int64) - done
            if not (quota > 0).any():
                continue
            used = j
            dest = [k for k in range(n) if (quota[:, k] > 0).any()]
            om = {k: self.omega(cur, k) for k in dest}
            for i in range(n):
                ks = [k for k in dest if quota[i, k] > 0 and self.E[i, k] > 0]
                if not ks:
                    continue
                if cancel():
                    raise SimulationCanceled()
                cand = np.flatnonzero((cur0 == i) & ~changed)
                if not cand.size:
                    continue
                tp = np.empty((cand.size, len(ks)), dtype=np.float32)
                for a, k in enumerate(ks):
                    t = om[k][cand] * self.E[i, k]
                    if Pot is not None:
                        t = t * Pot[cand, k]
                    if self.C is not None:
                        t = t * self.C[cand, k]
                    if W is not None:
                        t = t * W[cand, k]
                    r = _noise(self.rng, cand.size, self.p.alpha)
                    if r is not None:
                        t = t * r
                    tp[:, a] = t
                need = np.array([quota[i, k] for k in ks], dtype=np.int64)
                got = self._claim(tp, need)
                for a, k in enumerate(ks):
                    sel = cand[got == a]
                    cur[sel] = k
                    changed[sel] = True
                    done[i, k] += sel.size
        return cur, used

    @staticmethod
    def _claim(tp: np.ndarray, need: np.ndarray, rounds: int = 60) -> np.ndarray:
        """Tetapkan paling banyak need[a] sel untuk tiap kelas a. Konflik dimenangkan peringkat terbaik."""
        N, K = tp.shape
        got = np.full(N, -1, dtype=np.int16)
        need = need.copy()
        # urutan stabil: potensi sama besar diputus menurut indeks sel
        for _ in range(rounds):
            act = [a for a in range(K) if need[a] > 0]
            if not act:
                break
            best_rank = np.full(N, np.iinfo(np.int64).max, dtype=np.int64)
            best = np.full(N, -1, dtype=np.int16)
            claimed = False
            for a in act:
                free = np.flatnonzero((got < 0) & (tp[:, a] > 0))
                if not free.size:
                    need[a] = 0
                    continue
                v = tp[free, a]
                m = int(min(need[a], free.size))
                if m < free.size:
                    top = np.argpartition(-v, m - 1)[:m]
                else:
                    top = np.arange(free.size)
                top = top[np.lexsort((top, -v[top]))]
                rows = free[top]
                rank = np.arange(rows.size)
                win = rank < best_rank[rows]
                best_rank[rows[win]] = rank[win]
                best[rows[win]] = a
                claimed = True
            if not claimed:
                break
            hit = np.flatnonzero(best >= 0)
            got[hit] = best[hit]
            need -= np.bincount(best[hit], minlength=K)
        return got

    # --------------------------------------------------------------- roulette (FLUS)
    def _roulette(self, cur0: np.ndarray, D: np.ndarray, Pot: Optional[np.ndarray], W: Optional[np.ndarray],
                  cancel: Callable[[], bool]) -> tuple[np.ndarray, int]:
        n = self.n
        cur = cur0.copy()
        target = D.sum(0).astype(np.int64)
        count = np.bincount(cur, minlength=n).astype(np.int64)
        inertia = np.ones(n, dtype=np.float64)
        prev = target - count
        prev.copy()
        max_iter = self.p.iterations * 10
        size = max(1000, int(self.p.sample_share * cur.size))
        used = 0
        tol = np.maximum(1, (0.0005 * np.maximum(target, 1)).astype(np.int64))
        for it in range(1, max_iter + 1):
            gap = target - count
            if (np.abs(gap) <= tol).all():
                break
            if cancel():
                raise SimulationCanceled()
            used = it
            # inersia adaptif (Liu et al., 2017, pers. 3)
            if it > 2:
                for k in range(n):
                    if abs(gap[k]) <= abs(prev[k]) or prev[k] == 0 or gap[k] == 0:
                        continue
                    if gap[k] < prev[k] < 0:
                        inertia[k] *= prev[k] / gap[k]
                    elif 0 < prev[k] < gap[k]:
                        inertia[k] *= gap[k] / prev[k]
                inertia = np.clip(inertia, 0.01, 100)
            prev = gap
            s = self.rng.choice(cur.size, size=min(size, cur.size), replace=False)
            src = cur[s]
            tp = np.empty((s.size, n), dtype=np.float32)
            for k in range(n):
                t = self.omega(cur, k)[s] * self.E[src, k]
                if Pot is not None:
                    t = t * Pot[s, k]
                stay = src == k
                if self.C is not None:
                    t = np.where(stay, t, t * self.C[s, k])
                if W is not None:
                    t = np.where(stay, t, t * W[s, k])
                r = _noise(self.rng, s.size, self.p.alpha)
                if r is not None:
                    t = t * r
                tp[:, k] = np.where(stay, t * np.float32(inertia[k]), t)
            cum = np.cumsum(tp, axis=1)
            tot = cum[:, -1]
            pick = (self.rng.random(s.size, dtype=np.float32) * tot)[:, None]
            new = np.argmax(cum >= pick, axis=1)
            ok = (new != src) & (tot > 0) & (tp[np.arange(s.size), new] > 0)
            # hanya kelas yang masih kurang yang boleh menerima, dari kelas yang masih berlebih
            ok &= (gap[new] > 0) & (gap[src] < 0)
            idx = np.flatnonzero(ok)
            if not idx.size:
                continue
            idx = idx[self.rng.permutation(idx.size)]
            idx = idx[_cap_by(new[idx], np.maximum(gap, 0))]
            idx = idx[_cap_by(src[idx], np.maximum(-gap, 0))]
            count += np.bincount(new[idx], minlength=n) - np.bincount(src[idx], minlength=n)
            cur[s[idx]] = new[idx]
        return cur, used

    def step(self, cur: np.ndarray, D: np.ndarray, Pot: Optional[np.ndarray] = None, W: Optional[np.ndarray] = None,
             cancel: Callable[[], bool] = lambda: False) -> tuple[np.ndarray, int]:
        if self.p.method == "roulette":
            return self._roulette(cur, D, Pot, W, cancel)
        return self._stepwise(cur, D, Pot, W, cancel)


def _cap_by(labels: np.ndarray, cap: np.ndarray) -> np.ndarray:
    """Posisi elemen yang dipertahankan bila tiap label dibatasi cap[label] (yang pertama menang)."""
    order = np.argsort(labels, kind="stable")
    lab = labels[order]
    start = np.r_[0, np.flatnonzero(np.diff(lab)) + 1] if lab.size else np.array([], int)
    pos = np.arange(lab.size) - np.repeat(start, np.diff(np.r_[start, lab.size])) if lab.size else np.array([], int)
    return np.sort(order[pos < cap[lab]])


@dataclass
class DemandPlan:
    """Cara menentukan kuantitas perubahan."""

    mode: str = "trend"                         # trend | target | hybrid
    targets: dict = field(default_factory=dict)  # indeks kelas -> sel pada tahun target
    M: Optional[np.ndarray] = None               # pengganda pasangan kelas (skenario)
    M_start_year: Optional[int] = None


def convertible(cur: np.ndarray, allowed: np.ndarray, C: Optional[np.ndarray], W: Optional[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(sel kelas i yang boleh menjadi k, sel kelas i yang tidak boleh berubah) menurut E, C, dan W."""
    n = allowed.shape[0]
    cap = np.zeros((n, n), dtype=np.int64)
    can = np.zeros(cur.size, dtype=bool)
    for k in range(n):
        ok = allowed[cur, k] & (cur != k)
        if C is not None:
            ok &= C[:, k] > 0
        if W is not None:
            ok &= W[:, k] > 0
        cap[:, k] = np.bincount(cur[ok], minlength=n)
        can |= ok
    return cap, np.bincount(cur[~can], minlength=n).astype(np.int64)


def simulate(start: np.ndarray, cells: np.ndarray, shape: tuple[int, int], P: np.ndarray, base_interval: float,
             base_year: int, years: Sequence[int], params: CAParams, E: np.ndarray, plan: DemandPlan,
             potential: Optional[Callable[[np.ndarray], np.ndarray]] = None, C: Optional[np.ndarray] = None,
             weight: Optional[Callable[[int], Optional[np.ndarray]]] = None,
             cancel: Callable[[], bool] = lambda: False) -> Iterator[tuple[np.ndarray, StepReport]]:
    """Jalankan CA dari ``base_year`` ke setiap tahun pada ``years`` (menaik).

    ``start``: indeks kelas 1D untuk ``cells``. Menghasilkan (peta 1D, laporan langkah) per tahun.
    ``potential(cur)`` dipanggil setiap langkah sehingga driver dinamis ikut diperbarui.
    """
    n = P.shape[0]
    allowed = np.asarray(E) > 0
    np.fill_diagonal(allowed, True)
    eng = CAEngine(shape, cells, n, params, E, C)
    cur = start.astype(np.int16)
    base = np.bincount(cur, minlength=n).astype(np.int64)
    prev_year = base_year
    horizon = max(years) - base_year if len(years) else 1
    for y in years:
        if y <= prev_year:
            raise ValueError(tx("Tahun simulasi harus menaik dan setelah tahun dasar.", "Simulation years must increase after the base year."))
        r = (y - prev_year) / base_interval
        M = plan.M if plan.M is not None and (plan.M_start_year is None or y > plan.M_start_year) else None
        counts = np.bincount(cur, minlength=n).astype(np.int64)
        W = weight(y) if weight is not None else None
        col, warns, cap, locked = None, [], None, None
        if plan.mode != "trend":
            col, w1 = dm.target_counts(base, plan.targets, (y - base_year) / horizon, int(base.sum()))
            warns += w1
            cap, locked = convertible(cur, allowed, C, W)
        D, w2 = dm.step_matrix(plan.mode, counts, P, r, allowed, col, M, cap, locked)
        warns += w2
        new, used = eng.step(cur, D, potential(cur) if potential is not None else None, W, cancel)
        got = np.bincount(new, minlength=n).astype(np.int64)
        ch = np.bincount(cur.astype(np.int64) * n + new, minlength=n * n).reshape(n, n)
        rep = StepReport(int(y), D.sum(0), got, D, ch, used, warns)
        miss = np.abs(D - ch)[~np.eye(n, dtype=bool)].sum() if params.method == "stepwise" else np.abs(rep.shortfall).sum() / 2
        moves = D[~np.eye(n, dtype=bool)].sum()
        if moves and miss / moves > 0.01:
            rep.warnings.append(tx(
                f"{y}: {100 * miss / moves:.1f}% perubahan yang diminta tidak teralokasi karena sel yang boleh berubah habis (pembatas) atau iterasi habis.",
                f"{y}: {100 * miss / moves:.1f}% of the requested change could not be allocated because convertible cells ran out (constraints) or the iteration limit was reached."))
        cur, prev_year = new.astype(np.int16), y
        yield cur, rep
