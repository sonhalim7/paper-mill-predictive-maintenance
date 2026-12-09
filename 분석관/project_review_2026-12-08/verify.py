"""프로젝트 문서 외부 의견 검증. 실행: python verify.py  (입력은 읽기만, 화면 출력만)
데이터: ProcessMiner, CC BY-NC-SA 4.0 (비상업). 단순 규칙 R1~R3은 결과를 보기 전에 고정."""
import hashlib, re, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
A = Path(__file__).resolve().parents[2]
IN = A / "분석관" / "paper_break_2026-12-08"
LG = A / "코더" / "paper_break_lgbm_2026-12-08"
FT = A / "코더" / "paper_break_features_2026-12-08"
CSV = IN / "data_2026-12-08_변경내역.csv"
md5 = hashlib.md5(CSV.read_bytes()).hexdigest()
d = pd.read_csv(CSV, encoding="utf-8-sig", parse_dates=["time"])
assert d.shape == (18398, 63) and d.time.is_monotonic_increasing and d.time.is_unique and not d.isna().any().any()

def M(n): return pd.Timedelta(minutes=n)
def head(s): print(f"\n===== {s} =====")
# train_lgbm.py와 같은 정의
brk = d.y == 1
next_brk = d.time.where(brk).bfill()
since = d.time - d.time.where(brk).ffill().shift()
first = brk & ~(since <= M(60))
episode = first.cumsum().where(brk)
pre4 = ~brk & ((next_brk - d.time) <= M(4))
until = next_brk - d.time
normal = ~brk & ~(since <= M(60)) & ~(until <= M(60))
W = {"학습": ("1999-05-01", "1999-05-21"), "검증": ("1999-05-21", "1999-05-25"), "시험": ("1999-05-25", "1999-05-30")}
win = {n: (d.time >= lo) & (d.time < hi) for n, (lo, hi) in W.items()}
assert (brk.sum(), first.sum(), pre4.sum()) == (124, 96, 239)

head("1. 분할")
per_brk = pre4.groupby(next_brk).sum().reindex(d.time[brk], fill_value=0)
for n, m in win.items():
    bt = d.time[m & brk]
    print(n, d.time[m].min(), "~", d.time[m].max(), "전체행", int(m.sum()), "모델행", int((m & ~brk).sum()), "양성", int((m & pre4).sum()),
          "끊김", len(bt), "에피소드(고유)", episode[m & brk].nunique(), "첫끊김", int((m & first).sum()), "평가가능끊김", int((per_brk[bt] > 0).sum()),
          "평가가능첫끊김", int((per_brk[d.time[m & first]] > 0).sum()), "지종", sorted(d.x28[m].astype(int).unique().tolist()))

head("2. 라벨")
print("끊김당 양성행 수 분포", per_brk.value_counts().sort_index().to_dict())
seg_start = d.time.diff() > M(2)
last_gap = d.time.where(seg_start).ffill()
restart = (d.time - last_gap) < M(30)
print("공백>2분 뒤 30분 미만 행(라벨에서 제외 안 함): 모델행", int((restart & ~brk).sum()), "그중 양성", int((restart & pre4).sum()))
print("앞선 끊김 60분 이내인 모델행", int((~brk & (since <= M(60))).sum()), "그중 양성", int((pre4 & (since <= M(60))).sum()))
for f in (LG / "train_lgbm.py", FT / "features_lgbm.py"):
    for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
        if re.match(r"(pre|next_brk|since|first|episode) = |TASKS = |def window|y = pre|\s+\"예측\"", line):
            print(f"  {f.name}:{i}: {line.strip()}")

head("3. 센서 랭킹 (분석.md의 max-T, 원형 이동 5000회 seed 0)")
desc = pd.read_csv(IN / "태그설명.csv", encoding="utf-8-sig").set_index("열이름")["tag-description(원문)"]
sens = [c for c in d.columns[2:] if c not in ("x61", "x28")]
assert len(sens) == 59
ev = np.flatnonzero(first)
shifts = np.random.default_rng(0).integers(60, len(d) - 60, 5000)
pct = d.groupby("x28")[sens].rank(pct=True)
pct[brk] = np.nan

def compare(minutes):
    r = pct.set_index(d.time).rolling(f"{minutes}min", closed="left", min_periods=1).mean().to_numpy()
    obs = np.nanmean(r[ev], axis=0)
    null = np.array([np.nanmean(r[(ev + s) % len(d)], axis=0) for s in shifts])
    mu, sd = null.mean(0), null.std(0)
    t, tn = np.abs(obs - mu) / sd, np.abs(null - mu) / sd
    out = pd.DataFrame({"백분위": obs, "T": t, "p": (1 + (tn >= t).sum(0)) / 5001,
                        "p_보정": (1 + (tn.max(1)[:, None] >= t).sum(0)) / 5001}, index=sens)
    out["순위"] = out["T"].rank(ascending=False, method="min").astype(int)
    return out

res = {m: compare(m) for m in (10, 30, 60)}
assert [int((res[m].p_보정 < .05).sum()) for m in (10, 30, 60)] == [2, 4, 0]
top = res[30].sort_values("T", ascending=False).head(10)
print(top.assign(설명=desc[top.index]).round(3).to_string())
FOUR = ["x2", "x3", "x10", "x38"]
for m, t in res.items():
    print(f"{m}분", t.loc[FOUR, ["순위", "백분위", "T", "p", "p_보정"]].round(3).to_dict("index"))
diff = d[sens].diff().abs()
diff[d.time.diff() != M(2)] = np.nan
over = diff.gt(diff[~brk].quantile(.99)).where(diff.notna())
for nm, s in (("끊김행 급변", over[brk].mean()), ("한 행 전 급변", over.shift(1)[brk].mean())):
    rk = s.rank(ascending=False, method="min")
    print(nm, {c: (int(rk[c]), round(float(s[c]), 3)) for c in FOUR}, "| 상위5", s.sort_values(ascending=False).head(5).round(3).to_dict())
imp = pd.read_csv(LG / "중요도_SHAP.csv", encoding="utf-8-sig")
for task in ("원인", "예측"):
    g = imp[(imp.leaf == 100) & (imp.실험 == "B") & (imp.과제 == task)].set_index("센서")
    print("SHAP", task, "(60열, 학습)", g.loc[FOUR, "SHAP순위_학습"].to_dict())
gi = pd.read_csv(FT / "중요도_선택모델.csv", encoding="utf-8-sig")
gs = gi.groupby(gi.특징.str.split("_").str[0]).gain비중.sum()
gs = gs[gs.index.isin(sens)]
print("파생모델 gain 합(센서별, 59개)", {c: (int(gs.rank(ascending=False)[c]), round(float(gs[c]), 4)) for c in FOUR}, "| 상위5", gs.sort_values(ascending=False).head(5).round(3).to_dict())

head("4a. 꼬리 빈도: 직전30분(첫 끊김) vs 평상시")
pre30 = pd.Series(False, index=d.index)
for t in d.time[first]:
    pre30 |= (d.time >= t - M(30)) & (d.time < t) & ~brk
assert (pre30.sum(), normal.sum()) == (1369, 13772)
last6 = ~brk & (until <= M(6)) & first.where(brk).bfill().eq(True)
for c in ("x2", "x3"):
    q1, q99 = d.loc[~brk, c].quantile([.01, .99])
    z = (d[c] - d[c].mean()) / d[c].std()
    for nm, m in (("평상시", normal), ("직전30분", pre30), ("직전6~2분", last6)):
        print(c, nm, "n", int(m.sum()), "|z|>3", f"{(z[m].abs() > 3).mean():.2%}", "하위1%", f"{(d[c][m] < q1).mean():.2%}", "상위1%", f"{(d[c][m] > q99).mean():.2%}")
    j = diff[c].gt(diff.loc[~brk, c].quantile(.99)).where(diff[c].notna())
    for k in (-6, -4, -2):
        v = j.set_axis(d.time).reindex(d.time[first] + M(k)).dropna()
        print(c, f"{k}분 2분변화 평상99%초과", int(v.sum()), "/", len(v))

head("4b. 분산: 창별 30분 std (첫 끊김) vs 원형 이동")
for c in FOUR:
    roll = d[c].where(~brk).set_axis(d.time).rolling("30min", closed="left", min_periods=5).std().to_numpy()
    obs = np.nanmedian(roll[ev])
    null = np.array([np.nanmedian(roll[(ev + s) % len(d)]) for s in shifts])
    p_hi = (1 + (null >= obs).sum()) / 5001
    q = pd.Series(roll[ev]).dropna()
    print(c, "행pooled std 평상/직전", round(d.loc[normal, c].std(), 4), round(d.loc[pre30, c].std(), 4),
          "IQR", [round(float(d.loc[m, c].quantile(.75) - d.loc[m, c].quantile(.25)), 4) for m in (normal, pre30)],
          "| 창std 중앙값", round(float(obs), 4), "IQR", q.quantile([.25, .75]).round(4).tolist(), "n", len(q),
          "이동기준", round(float(null.mean()), 4), "p(증가,단측,보정전)", round(float(p_hi), 4))

head("4c. 직전 6~2분 변화 |x(-2)-x(-6)|")
s6 = d.set_index("time")
for c in FOUR:
    ch = (s6[c] - s6[c].reindex(s6.index - M(4)).to_numpy())
    lim = ch[~brk.to_numpy()].abs().quantile(.99)
    for end in (-2, -30):
        a = s6[c].reindex(d.time[first] + M(end)).to_numpy()
        b = s6[c].reindex(d.time[first] + M(end - 4)).to_numpy()
        v = (a - b)[~np.isnan(a - b)]
        print(c, f"끝 {end}분", "n", len(v), "|변화|>평상99%", int((np.abs(v) > lim).sum()), "중앙값", round(float(np.median(v)), 4),
              "IQR", np.round(np.quantile(v, [.25, .75]), 4).tolist())

head("4d. 지종 변경 직후")
chg = d.x28.ne(d.x28.shift()) & d.x28.shift().notna()
for m in (30, 60, 120):
    recent = chg.astype(float).set_axis(d.time).rolling(f"{m}min").max().set_axis(d.index).eq(1)
    print(f"{m}분 이내: 전체끊김", int(recent[brk].sum()), "/ 124 | 첫끊김", int(recent[first].sum()), "/ 96 | 비끊김 행", f"{recent[~brk].mean():.2%}", int(recent[~brk].sum()))
print("지종 변경", int(chg.sum()))

head("4e. 시각대·요일")
for nm, key in (("2시간대", d.time.dt.hour // 2 * 2), ("요일(0=월)", d.time.dt.dayofweek)):
    k = key.to_numpy()
    n = np.bincount(k)
    y = d.y.to_numpy()
    def chi(v):
        e = n * v.mean()
        o = np.bincount(k, weights=v, minlength=len(n))
        return np.nansum((o[n > 0] - e[n > 0]) ** 2 / e[n > 0])
    obs = chi(y)
    p = (1 + sum(chi(np.roll(y, s)) >= obs for s in shifts)) / 5001
    t = d.groupby(key).agg(행=("y", "size"), 끊김=("y", "sum"))
    t["첫끊김"] = first.groupby(key).sum()
    t["per1000"] = (t.끊김 / t.행 * 1000).round(1)
    print(nm, "원형이동 p", round(p, 3)); print(t.to_string())
print("날짜 수(요일별)", d.time.dt.normalize().drop_duplicates().dt.dayofweek.value_counts().sort_index().to_dict())

head("4f. 60분 내 재발")
iv = d.time[brk].diff()
print("앞선 끊김 60분 이내인 끊김", int((iv <= M(60)).sum()), "/ 124, 간격 n", iv.count())

head("4g. x61")
print("x61=1", int(d.x61.sum()), "그중 y=1", int(d.x61[brk].sum()), "| y=0인데 x61=1", int(d.x61[~brk].sum()))
nxt = (d.time.shift(-1) - d.time)[brk].dt.total_seconds() / 60
print("끊김 다음 기록까지(분) n", int(nxt.count()), "2분", int((nxt == 2).sum()), "초과", int((nxt > 2).sum()), "중앙값", nxt.median())
print("x61=1 끊김 중 다음 기록이 2분 뒤", int(((nxt == 2) & (d.x61[brk] == 1)).sum()))

head("4h. 태그 (원본 xlsx tag-map 대조)")
tm = pd.read_excel(IN / "원본" / "processminer-rare-event-mts.xlsx", sheet_name="tag-map").set_index("id")
for c in FOUR:
    assert tm.loc[c, "tag-description"] == desc[c]
    print(c, tm.loc[c, "tagid"], "|", desc[c])

head("5. 단순 규칙 vs LightGBM 1%")
tr = win["학습"] & ~brk
mu, sd = d.loc[tr, FOUR].mean(), d.loc[tr, FOUR].std()
q = d.loc[tr, FOUR].quantile([.005, .99, .995])
print("학습 통계(y=0 행)", len(d[tr]), "\n", pd.DataFrame({"평균": mu, "std": sd}).T.round(4).to_string(), "\n", q.round(4).to_string())
three = ["x2", "x3", "x38"]
rules = {"R1 x2|x3|x38 |z|>3": (((d[three] - mu[three]) / sd[three]).abs() > 3).any(axis=1),
         "R2 x2|x3|x38 학습 0.5~99.5% 밖": (d[three].lt(q.loc[.005, three]) | d[three].gt(q.loc[.995, three])).any(axis=1),
         "R3 x10|x38 학습 99% 초과": d[["x10", "x38"]].gt(q.loc[.99, ["x10", "x38"]]).any(axis=1)}

def hits(al, idx):  # train_lgbm.py alarms_hit와 같은 계산
    seen = pd.Series(al, index=idx).groupby(next_brk.where(pre4).loc[idx]).max()
    info = pd.DataFrame({"ep": episode[brk].to_numpy()}, index=d.time[brk])
    info = info.loc[info.index.isin(d.time.loc[idx.min():idx.max()])]
    info["hit"] = seen.reindex(info.index)
    return int((info.hit == 1).sum()), int(info.hit.notna().sum()), int(info.groupby("ep").hit.max().eq(1).sum()), int(info.ep.nunique())

def report(name, al, n):
    idx = d.index[win[n] & ~brk]
    y, al = pre4[idx].to_numpy(), np.asarray(al).astype(bool)
    h = hits(al.astype(int), idx)
    null = np.array([hits(np.roll(al, k).astype(int), idx) for k in range(30, len(al) - 30, 7)])
    fp, days = int((al & ~y).sum()), len(y) * 2 / 1440
    after = int((al & restart[idx].to_numpy()).sum())
    print(f"{name} | {n} | 끊김 {h[0]}/{h[1]} | 에피소드 {h[2]}/{h[3]} | 맞은/알람 {int((al & y).sum())}/{int(al.sum())} | 오경보 {fp} (하루 {fp / days:.1f}) "
          f"| 우연(이동) 평균 끊김 {null[:, 0].mean():.2f} p_끊김 {(1 + (null[:, 0] >= h[0]).sum()) / (1 + len(null)):.3f} | 공백뒤30분 알람 {after}")
    return h[0], h[1], fp

for n in ("검증", "시험"):
    for name, al in rules.items():
        report(name, al[win[n] & ~brk], n)
lg = {"LGBM 현재값 1%": (pd.read_csv(LG / "행별점수.csv", encoding="utf-8-sig").query("leaf == 100 and 과제 == '예측' and 실험 == 'B'"),
                     pd.read_csv(LG / "문턱지표.csv", encoding="utf-8-sig").query("leaf == 100 and 과제 == '예측' and 실험 == 'B' and 규칙 == '검증오경보율1%'")),
      "LGBM 파생 1%": (pd.read_csv(FT / "행별점수.csv", encoding="utf-8-sig").query("모델.str.startswith('선택')"),
                    pd.read_csv(FT / "문턱지표.csv", encoding="utf-8-sig").query("모델.str.startswith('선택') and 규칙 == '검증오경보율1%'"))}
for name, (sc, th) in lg.items():
    for n in ("검증", "시험"):
        s, t = sc[sc.구간 == n], th[th.구간 == n].iloc[0]
        assert (pd.to_datetime(s.time).to_numpy() == d.time[win[n] & ~brk].to_numpy()).all()
        got = report(name, s.점수.to_numpy() >= t.문턱, n)
        assert got == (t.감지끊김, t.평가가능끊김, t.오경보FP), (name, n, got)  # 저장된 결과 재현

head("6. 환경·불균형 처리")
import importlib.metadata as md
print("Python", sys.version.split()[0], {p: md.version(p) for p in ("pandas", "numpy", "matplotlib", "lightgbm", "scikit-learn")})
for f in (LG / "train_lgbm.py", FT / "features_lgbm.py"):
    print(f.name, re.findall(r"scale_pos_weight|is_unbalance|class_weight|pos_bagging|neg_bagging|SMOTE|imblearn|weight=|resample", f.read_text(encoding="utf-8")))
assert hashlib.md5(CSV.read_bytes()).hexdigest() == md5
print("입력 md5 불변", md5)
