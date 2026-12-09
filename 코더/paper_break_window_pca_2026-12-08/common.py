"""공통: 입력 읽기(읽기 전용), 라벨·분할(train_lgbm.py와 동일), 빠른 PR/ROC.
데이터: ProcessMiner, CC BY-NC-SA 4.0 (비상업)."""
import hashlib, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).resolve().parent
IN = OUT.parents[1] / "분석관" / "paper_break_2026-12-08"
OLD = OUT.parent / "paper_break_lgbm_2026-12-08"
FEAT = OUT.parent / "paper_break_features_2026-12-08"
CSV = IN / "data_2026-12-08_변경내역.csv"
MD5 = hashlib.md5(CSV.read_bytes()).hexdigest()
d = pd.read_csv(CSV, encoding="utf-8-sig", parse_dates=["time"])
assert d.shape == (18398, 63) and d.time.is_monotonic_increasing and d.time.is_unique and not d.isna().any().any()

mins = pd.Timedelta(minutes=1)
brk = d.y == 1
next_brk = d.time.where(brk).bfill()
since = d.time - d.time.where(brk).ffill().shift()
first = brk & ~(since <= 60 * mins)
episode = first.cumsum().where(brk)
until = next_brk - d.time
normal = ~brk & ~(since <= 60 * mins) & ~(until <= 60 * mins)
HORIZONS = (4, 10, 30)
LABEL = {h: ~brk & (until <= h * mins) for h in HORIZONS}

def day(n): return pd.Timestamp(f"1999-05-{n:02d}")
def window(lo, hi): return (d.time >= day(lo)) & (d.time < day(hi)) & ~brk

# run -> (학습, 문턱·조기종료, {평가이름: 마스크})
RUNS = {"main": (window(1, 21), window(21, 25), {"검증": window(21, 25), "시험": window(25, 30)})}
RUNS |= {f"WF{i}": (window(1, v), window(v, e), {f"WF 05-{e}~{end - 1}": window(e, end)})
         for i, (v, e, end) in enumerate(((9, 13, 17), (13, 17, 21), (17, 21, 25)), 1)}

assert [(int(m.sum()), int(LABEL[4][m].sum())) for m in (window(1, 21), window(21, 25), window(25, 30))] == [(12861, 161), (2681, 36), (2732, 42)]
for h in HORIZONS:                      # 어느 구간에서도 라벨이 구간 밖의 끊김을 가리키지 않는다
    for tr, va, evs in RUNS.values():
        for m in (tr, va, *evs.values()):
            assert next_brk[m & LABEL[h]].isin(d.time[(d.time >= d.time[m].min()) & (d.time <= d.time[m].max() + h * mins)]).all()
            end = d.time[m].max().normalize() + pd.Timedelta(days=1)
            assert (next_brk[m & LABEL[h]] < end).all(), "라벨이 구간 경계를 넘음"
    for tr, va, evs in RUNS.values():
        for ev in evs.values():
            assert d.time[tr].max() < d.time[ev].min()

def check_input():
    assert hashlib.md5(CSV.read_bytes()).hexdigest() == MD5, "입력 파일이 바뀜"

def save(name, df):
    df.to_csv(OUT / name, index=False, encoding="utf-8-sig")

def pr_roc(Y, score, W=None):
    """Y: (m, n) 라벨 여러 벌, W: (m, n) 표본 가중(부트스트랩 중복수). 점수는 고정. 동점은 sklearn과 같게 묶는다."""
    o = np.argsort(-score, kind="stable")
    last = np.r_[np.flatnonzero(np.diff(score[o])), len(score) - 1]
    Y = np.atleast_2d(Y)[:, o]
    W = np.ones_like(Y, dtype=float) if W is None else np.atleast_2d(W)[:, o].astype(float)
    Y, W = np.broadcast_arrays(Y, W)
    tp, n = np.cumsum(W * Y, 1)[:, last], np.cumsum(W, 1)[:, last]
    fp = n - tp
    P, N = tp[:, -1:], fp[:, -1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        dtp = np.diff(tp, axis=1, prepend=0)
        ap = (dtp * np.where(n > 0, tp / np.maximum(n, 1e-300), 0)).sum(1) / P[:, 0]
        roc = (dtp * (N - fp + np.diff(fp, axis=1, prepend=0) / 2)).sum(1) / (P[:, 0] * N[:, 0])
        base = P[:, 0] / n[:, -1]
    return ap, roc, base

def block_weights(times, hours, n_boot=2000, seed=0):
    block = ((times - times.iloc[0]) // pd.Timedelta(hours=hours)).to_numpy()
    _, inv = np.unique(block, return_inverse=True)
    k = inv.max() + 1
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(n_boot)])[:, inv]

def ci(v): return np.nanpercentile(v, [2.5, 97.5])
