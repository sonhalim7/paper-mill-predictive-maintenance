"""직전 4분 예측에 과거 파생변수를 더하면 나아지는가. x61 제외, 라벨·분할은 train_lgbm.py와 동일.
실행: python features_lgbm.py          (전체)
      python features_lgbm.py --dry    (seed 1개, 시험 구간을 아예 열지 않는 점검용)
데이터: ProcessMiner, CC BY-NC-SA 4.0 (비상업). 입력은 읽기만 한다.

사전 고정: 후보 = 특징 4종 x min_data_in_leaf {100, 10} = 8개.
선택 = [walk-forward 3구간 + 검증]의 (PR-AUC / 양성비율) 평균이 가장 큰 후보 1개.
시험 구간은 선택 뒤 그 후보에만 적용. 비교 대상 '기존'은 앞 실험의 저장 점수(현재값만, leaf100, 10 seed)."""
import hashlib, sys, time as clock
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc, precision_recall_curve

sys.stdout.reconfigure(encoding="utf-8")
DRY = "--dry" in sys.argv
OUT = Path(__file__).resolve().parent
IN = OUT.parents[1] / "분석관" / "paper_break_2026-12-08"
OLD = OUT.parent / "paper_break_lgbm_2026-12-08"
CSV = IN / "data_2026-12-08_변경내역.csv"
SEEDS = range(1 if DRY else 2)   # seed 1개에 약 8분이라 20분 안쪽이 되도록 2개
N_BOOT, BLOCK_H = 2000, 6
LAGS = {6: 3, 10: 5, 30: 15}          # 분 -> 2분 행 수
PARAMS = dict(objective="binary", metric="average_precision", learning_rate=0.01, num_leaves=15,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              deterministic=True, force_row_wise=True, verbosity=-1)
ROUNDS, STOP = 3000, 200
t0 = clock.time()

md5 = hashlib.md5(CSV.read_bytes()).hexdigest()
d = pd.read_csv(CSV, encoding="utf-8-sig", parse_dates=["time"])
assert d.shape == (18398, 63) and d.time.is_monotonic_increasing and d.time.is_unique and not d.isna().any().any()
CUR = [f"x{i}" for i in range(1, 61)]
SENS = [c for c in CUR if c != "x28"]

def derive(df):
    """t와 그 이전 행만 사용. 2분 간격이 끊기면 새 구간이고, 창이 구간을 넘으면 NaN."""
    seg = df.time.diff().ne(pd.Timedelta(minutes=2)).cumsum()
    g = df[SENS].groupby(seg)
    parts = {"d": [], "m": [], "s": []}
    for m, k in LAGS.items():
        parts["d"].append(g.diff(k).add_suffix(f"_d{m}"))
        roll = g.rolling(k + 1, min_periods=k + 1)
        parts["m"].append(roll.mean().droplevel(0).add_suffix(f"_m{m}"))
        parts["s"].append(roll.std().droplevel(0).add_suffix(f"_s{m}"))
    step = df.x28.groupby(seg).diff()
    chg = step.ne(0).astype(float).where(step.notna())
    g28 = pd.DataFrame({"x28_diff": step,
                        "x28_chg30": chg.groupby(seg).rolling(15, min_periods=15).max().droplevel(0)})
    return {**{k: pd.concat(v, axis=1).loc[df.index] for k, v in parts.items()}, "g": g28.loc[df.index]}

F = derive(d)
# --- 누출·공백 점검 ---
for cut in (500, 7000, 15000):                     # 미래를 잘라내도 과거 특징이 같아야 한다
    part = derive(d.iloc[:cut])
    for k in F:
        np.testing.assert_allclose(part[k].to_numpy(), F[k].iloc[:cut].to_numpy(), rtol=0, atol=1e-8, equal_nan=True)
for m, k in LAGS.items():                          # 정확히 m분 이어진 곳에서만 값이 있고, 값은 x(t)-x(t-m)
    ok = (d.time - d.time.shift(k)) == pd.Timedelta(minutes=m)
    for suf, key in (("d", "d"), ("m", "m"), ("s", "s")):
        assert (F[key][f"x1_{suf}{m}"].notna() == ok).all(), (m, suf)
    np.testing.assert_allclose(F["d"][f"x1_d{m}"][ok], (d.x1 - d.x1.shift(k))[ok])
    i = np.flatnonzero(ok)[1234]
    np.testing.assert_allclose(F["m"][f"x1_m{m}"].iloc[i], d.x1.iloc[i - k:i + 1].mean())

SETS = {"C0_현재값": [], "C1_차분": ["d", "g"], "C2_이동평균표준편차": ["m", "s", "g"], "C3_전부": ["d", "m", "s", "g"]}
X = pd.concat([d[CUR]] + [F[k] for k in "dmsg"], axis=1)
COLS = {n: CUR + [c for k in keys for c in F[k].columns] for n, keys in SETS.items()}
assert not {"time", "y", "x61"} & set(X.columns) and X.columns.is_unique

# --- 라벨·분할 (train_lgbm.py와 동일) ---
brk = d.y == 1
mins = pd.Timedelta(minutes=1)
next_brk = d.time.where(brk).bfill()
since = d.time - d.time.where(brk).ffill().shift()
first = brk & ~(since <= 60 * mins)
episode = first.cumsum().where(brk)
pre = ~brk & ((next_brk - d.time) <= 4 * mins)
y = pre.astype(int)
def window(lo, hi): return (d.time >= lo) & (d.time < hi) & ~brk
def day(n): return f"1999-05-{n:02d}"
SPLIT = {"학습": window(day(1), day(21)), "검증": window(day(21), day(25)), "시험": window(day(25), day(30))}
assert [(int(m.sum()), int(y[m].sum())) for m in SPLIT.values()] == [(12861, 161), (2681, 36), (2732, 42)]
FOLDS = {f"WF 05-{e}~{end - 1}": (window(day(1), day(v)), window(day(v), day(e)), window(day(e), day(end)))
         for v, e, end in ((9, 13, 17), (13, 17, 21), (17, 21, 25))}

def fit(cols, tr, va, leaf):
    out = []
    for s in SEEDS:
        dtr = lgb.Dataset(X.loc[tr, cols], y[tr], categorical_feature=["x28"])
        dva = lgb.Dataset(X.loc[va, cols], y[va], reference=dtr)
        out.append(lgb.train({**PARAMS, "min_data_in_leaf": leaf, "seed": s}, dtr, ROUNDS, valid_sets=[dva],
                             callbacks=[lgb.early_stopping(STOP, verbose=False)]))
    return out
def predict(models, cols, rows):
    return np.mean([m.predict(X.loc[rows, cols], num_iteration=m.best_iteration) for m in models], axis=0)

# --- 1. 선택: 시험 구간 없이 ---
sel, kept = [], {}
for name, cols in COLS.items():
    for leaf in (100, 10):
        main = fit(cols, SPLIT["학습"], SPLIT["검증"], leaf)
        evals = {fn: (ev, predict(fit(cols, tr, va, leaf), cols, ev)) for fn, (tr, va, ev) in FOLDS.items()}
        evals["검증"] = (SPLIT["검증"], predict(main, cols, SPLIT["검증"]))
        for fn, (ev, p) in evals.items():
            sel.append(dict(후보=name, leaf=leaf, 입력열수=len(cols), 평가=fn, 행=int(ev.sum()), 양성=int(y[ev].sum()),
                            양성비율=y[ev].mean(), PR_AUC=ap(y[ev], p), 배수=ap(y[ev], p) / y[ev].mean(), ROC_AUC=auc(y[ev], p),
                            메인모델_트리수=" ".join(str(m.best_iteration) for m in main)))
        kept[name, leaf] = main
        print(f"{name} leaf{leaf} 완료 {clock.time() - t0:.0f}s", flush=True)
sel = pd.DataFrame(sel)
rank = sel.groupby(["후보", "leaf", "입력열수"], as_index=False)[["배수", "ROC_AUC"]].mean().sort_values("배수", ascending=False)
old_wf = pd.read_csv(OLD / "walkforward.csv", encoding="utf-8-sig").query("leaf == 100 and 과제 == '예측' and 실험 == 'B'")
old = pd.read_csv(OLD / "행별점수.csv", encoding="utf-8-sig").query("leaf == 100 and 과제 == '예측' and 실험 == 'B'")
def old_scores(n):
    o = old[old.구간 == n]
    assert (pd.to_datetime(o.time).to_numpy() == d.time[SPLIT[n]].to_numpy()).all() and (o.라벨.to_numpy() == y[SPLIT[n]].to_numpy()).all()
    return o.점수.to_numpy()
old_lift = np.mean(list(old_wf.PR_AUC / old_wf.양성비율) + [ap(y[SPLIT["검증"]], old_scores("검증")) / y[SPLIT["검증"]].mean()])
print("\n== 선택 순위 ==\n" + rank.round(3).to_string(index=False), "\n기존(참고) 배수", round(old_lift, 3))
best, leaf = rank.iloc[0].후보, int(rank.iloc[0].leaf)
print("선택:", best, "leaf", leaf)
if DRY:
    print(f"dry 종료 {clock.time() - t0:.0f}s (시험 구간 미사용)")
    sys.exit()

# --- 2. 시험: 선택 후보 1개 + 기존 ---
def hits(alarm, idx):
    target = next_brk.where(pre).loc[idx]
    seen = pd.Series(alarm, index=idx).groupby(target).max()
    info = pd.DataFrame({"ep": episode[brk].to_numpy(), "first": first[brk].to_numpy()}, index=d.time[brk])
    info = info.loc[info.index.isin(d.time.loc[idx.min():idx.max()])]
    info["hit"] = seen.reindex(info.index)
    f = info[info["first"]]
    return (int((info.hit == 1).sum()), int(info.hit.notna().sum()), int(info.groupby("ep").hit.max().eq(1).sum()),
            int(info.ep.nunique()), int((f.hit == 1).sum()), int(f.hit.notna().sum()))
def boot(idx):
    block = ((d.time[idx] - d.time[idx[0]]) // pd.Timedelta(hours=BLOCK_H)).to_numpy()
    groups = [np.flatnonzero(block == b) for b in np.unique(block)]
    rng = np.random.default_rng(0)
    return [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(N_BOOT)]
def ci(v): return np.nanpercentile(v, [2.5, 97.5])

models = {"기존_현재값(10seed)": {n: old_scores(n) for n in ("검증", "시험")},
          f"선택_{best}_leaf{leaf}(2seed)": {n: predict(kept[best, leaf], COLS[best], SPLIT[n]) for n in ("검증", "시험")}}
met, thr, rows, bs = [], [], [], {}
for name, sc in models.items():
    for n in ("검증", "시험"):
        idx = d.index[SPLIT[n]]
        yy, p = y[idx].to_numpy(), sc[n]
        bi = [b for b in boot(idx) if 0 < yy[b].sum() < len(b)]
        bp, br = np.array([ap(yy[b], p[b]) for b in bi]), np.array([auc(yy[b], p[b]) for b in bi])
        bs[name, n] = bp, br
        shifts = range(30, len(yy) - 30)
        npr, nroc = np.array([ap(np.roll(yy, k), p) for k in shifts]), np.array([auc(np.roll(yy, k), p) for k in shifts])
        met.append(dict(모델=name, 구간=n, 행=len(yy), 양성=int(yy.sum()), 양성비율_PR기준선=yy.mean(),
                        PR_AUC=ap(yy, p), PR_하한=ci(bp)[0], PR_상한=ci(bp)[1], ROC_AUC=auc(yy, p), ROC_하한=ci(br)[0], ROC_상한=ci(br)[1],
                        이동기준_PR_p=(1 + (npr >= ap(yy, p)).sum()) / (1 + len(npr)),
                        이동기준_ROC_p=(1 + (nroc >= auc(yy, p)).sum()) / (1 + len(nroc))))
        rows.append(pd.DataFrame(dict(time=d.time[idx], 모델=name, 구간=n, 라벨=yy, 점수=p)))
    pv, yv = sc["검증"], y[SPLIT["검증"]].to_numpy()
    pr, rc, th = precision_recall_curve(yv, pv)
    rules = {"검증F1최대": th[np.argmax(2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12))],
             "검증오경보율1%": np.nextafter(np.quantile(pv[yv == 0], .99), np.inf)}
    for rule, t in rules.items():
        for n in ("검증", "시험"):
            idx = d.index[SPLIT[n]]
            yy, al = y[idx].to_numpy(), (sc[n] >= t).astype(int)
            tp, fp = int((al & yy).sum()), int((al & (1 - yy)).sum())
            bi = boot(idx)
            bprec = [yy[b][al[b] == 1].mean() if al[b].any() else np.nan for b in bi]
            brec = [al[b][yy[b] == 1].mean() if yy[b].any() else np.nan for b in bi]
            h, null = hits(al, idx), np.array([hits(np.roll(al, k), idx) for k in range(30, len(al) - 30, 7)])
            days = len(yy) * 2 / 1440
            thr.append(dict(모델=name, 규칙=rule, 문턱=t, 구간=n, 알람행=int(al.sum()), TP=tp, 오경보FP=fp, 음성행=len(yy) - int(yy.sum()),
                            precision=tp / al.sum() if al.sum() else np.nan, precision_하한=ci(bprec)[0], precision_상한=ci(bprec)[1],
                            recall=tp / yy.sum(), recall_하한=ci(brec)[0], recall_상한=ci(brec)[1],
                            가동일수=days, 가동1일당_오경보행=fp / days, 감지끊김=h[0], 평가가능끊김=h[1], 감지에피소드=h[2], 전체에피소드=h[3],
                            감지첫끊김=h[4], 평가가능첫끊김=h[5], 이동기준_감지에피소드평균=null[:, 2].mean(),
                            이동기준_p_에피소드=(1 + (null[:, 2] >= h[2]).sum()) / (1 + len(null))))
a, b = list(models)
diff = []
for n in ("검증", "시험"):
    yy = y[SPLIT[n]]
    dp, dr = bs[b, n][0] - bs[a, n][0], bs[b, n][1] - bs[a, n][1]
    diff.append(dict(구간=n, PR차_선택minus기존=ap(yy, models[b][n]) - ap(yy, models[a][n]), PR차_하한=ci(dp)[0], PR차_상한=ci(dp)[1],
                     ROC차=auc(yy, models[b][n]) - auc(yy, models[a][n]), ROC차_하한=ci(dr)[0], ROC차_상한=ci(dr)[1]))
gain = np.mean([(g := m.feature_importance("gain", iteration=m.best_iteration)) / max(g.sum(), 1e-12) for m in kept[best, leaf]], axis=0)
imp = pd.DataFrame({"특징": COLS[best], "gain비중": gain}).sort_values("gain비중", ascending=False)

def save(name, df): df.to_csv(OUT / name, index=False, encoding="utf-8-sig")
met, thr, diff = map(pd.DataFrame, (met, thr, diff))
for name, df in (("선택_후보별_평가.csv", sel), ("선택_순위.csv", rank), ("지표.csv", met), ("문턱지표.csv", thr),
                 ("선택minus기존.csv", diff), ("중요도_선택모델.csv", imp), ("행별점수.csv", pd.concat(rows))):
    save(name, df)
assert hashlib.md5(CSV.read_bytes()).hexdigest() == md5
seg = d.time.diff().ne(2 * mins).cumsum()
chg = d.x28.ne(d.x28.shift()) & d.x28.shift().notna()
print("\n지종 변경", int(chg.sum()), "중 공백 없이 이어진 것", int((chg & seg.eq(seg.shift())).sum()))
for m, k in LAGS.items():
    ok = F["d"][f"x1_d{m}"].notna()
    print(f"{m}분 창 결측: 전체", int((~ok & ~brk).sum()), "/", int((~brk).sum()), "| 양성", int((~ok & pre).sum()), "/", int(pre.sum()))
for title, df in (("지표", met), ("문턱", thr), ("차이", diff), ("중요도", imp.head(15))):
    print(f"\n== {title} ==\n" + df.round(4).to_csv(index=False))
print("\n== 후보별 ==\n" + sel[["후보", "leaf", "평가", "양성", "PR_AUC", "배수", "ROC_AUC", "메인모델_트리수"]].round(3).to_csv(index=False))
print(f"총 {clock.time() - t0:.0f}s")
