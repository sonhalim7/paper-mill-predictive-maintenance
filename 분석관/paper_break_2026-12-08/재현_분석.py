"""제지 용지 끊김 데이터 정리·기초 분석·누출 점검. 실행: python 재현_분석.py (원본 폴더의 xlsx 필요)
데이터: ProcessMiner, CC BY-NC-SA 4.0 (비상업). 원본은 읽기만 한다."""
import hashlib, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
BASE = Path(__file__).resolve().parent
SRC = BASE / "원본" / "processminer-rare-event-mts.xlsx"
CSV = BASE / "data_2026-12-08_변경내역.csv"
assert hashlib.md5(SRC.read_bytes()).hexdigest() == "ba24350d46a63b36a0d2116ee9873f5b", "원본이 figshare 파일과 다름"

def head(s): print(f"\n===== {s} =====")
def mins(n): return pd.Timedelta(minutes=n)

# --- 1. CSV, 태그설명 ---
raw = pd.read_excel(SRC, sheet_name="data")
d = raw.sort_values("time", kind="stable").reset_index(drop=True)
d.to_csv(CSV, index=False, encoding="utf-8-sig")
back = pd.read_csv(CSV, encoding="utf-8-sig", parse_dates=["time"])
num = raw.columns[1:]
changed = int((~np.isclose(back[num], raw[num], rtol=1e-12, atol=0)).sum() + (back.time != raw.time).sum())
head("뼈대")
print("원본", raw.shape, "사본", back.shape, "값이 바뀐 칸", changed, "행 순서 변경", int((raw.time != d.time).sum()))
assert changed == 0 and back.shape == raw.shape
print("결측", int(d.isna().sum().sum()), "중복시각", int(d.time.duplicated().sum()), "완전중복", int(d.duplicated().sum()))
print("기간", d.time.min(), "~", d.time.max(), "날짜수", d.time.dt.date.nunique())
print("y", d.y.value_counts().to_dict(), "x61", d.x61.value_counts().to_dict())
print("x28", d.x28.value_counts().sort_index().to_dict())
print("분산0 열", [c for c in d.columns[1:] if d[c].nunique() < 2])
print("999류 센티넬 칸", int(d.iloc[:, 2:].isin([999, -999, 9999, -9999]).sum().sum()))

tm = pd.read_excel(SRC, sheet_name="tag-map")
tm = tm.set_index("id").loc[raw.columns].reset_index()  # id 열로 대응(순서 가정 아님)
assert len(tm) == len(raw.columns) == 63 and tm["id"].is_unique
tm = tm[["id", "tagid", "tag-description"]]
tm.columns = ["열이름", "tagid(원문)", "tag-description(원문)"]
tm.to_csv(BASE / "태그설명.csv", index=False, encoding="utf-8-sig")

# --- 2. 시간 공백 ---
gap = d.time.diff().dt.total_seconds() / 60
nxt = gap.shift(-1)
brk = d.y == 1
head("시간 공백")
print("간격(분) 2분", int((gap == 2).sum()), "2분 초과", int((gap > 2).sum()), "최대", gap.max())
print("끊김 행 뒤 공백>2분", int((nxt[brk] > 2).sum()), "/", int(brk.sum()), "| 비끊김 행 뒤 공백>2분", int((nxt[~brk] > 2).sum()), "/", int((~brk).sum()))
a = nxt[brk & (nxt > 2)]
print("끊김 뒤 공백(분) n", len(a), "중앙값", a.median(), "IQR", a.quantile(.25), a.quantile(.75), "min", a.min(), "max", a.max())
print("끊김과 무관한 공백(분)", nxt[~brk & (nxt > 2)].tolist())
print("빠진 2분 칸 수", int((gap[gap > 2] / 2 - 1).sum()), "/ 전체 2분 격자", int((d.time.max() - d.time.min()) / mins(2)) + 1)

# --- 3. 연속행·에피소드 ---
head("끊김 연속·에피소드")
run = (brk != brk.shift()).cumsum()
print("연속 y=1 길이 분포(행 기준)", d[brk].groupby(run[brk]).size().value_counts().to_dict())
bt = d.time[brk]
iv = bt.diff().dt.total_seconds().div(60)
print("끊김 간 간격(분) n", iv.count(), "중앙값", iv.median(), "IQR", iv.quantile(.25), iv.quantile(.75), "min", iv.min(), "max", iv.max())
for w in (30, 60, 120):
    print(f"{w}분 이내를 한 묶음 -> 에피소드", int(1 + (iv > w).sum()))
day = d.groupby(d.time.dt.date).agg(rows=("y", "size"), breaks=("y", "sum"))
print("일별 끊김 중앙값", day.breaks.median(), "IQR", day.breaks.quantile(.25), day.breaks.quantile(.75))
print(day.to_string())

# --- 4. x61 / y 행 누출 ---
head("x61 vs y")
print(pd.crosstab(d.y, d.x61))
for k in (-2, -1, 0, 1, 2):
    print(f"끊김 행 기준 {k:+d}행에서 x61=1 :", int(d.x61.shift(-k)[brk].sum()))

head("y=1 행 자체의 급변(직전 2분 대비 |변화|가 평상시 99% 분위 초과한 비율)")
sens = [c for c in d.columns[2:] if c not in ("x61", "x28")]
diff = d[sens].diff().abs()
diff[gap != 2] = np.nan
lim = diff[~brk].quantile(.99)
over = diff.gt(lim).where(diff.notna())
jump = pd.DataFrame({"끊김행": over[brk].mean(), "한행전": over.shift(1)[brk].mean(), "평상시": over[~brk].mean()})
print("유효 끊김행 수", int(diff[brk].iloc[:, 0].count()))
print(jump.sort_values("끊김행", ascending=False).head(8).round(3).to_string())

head("고정 극단값(확인 후보)")
for c in ("x51", "x32", "x25"):
    m = d[c] == d[c].min()
    print(c, "최솟값", d[c].min(), "행", int(m.sum()), "중앙값", d[c].median(), "그중 y=1", int(d.y[m].sum()))

# --- 5. 끊김 직전 vs 평상시 ---
since = d.time - d.time.where(brk).ffill().shift()
until = d.time.where(brk).bfill() - d.time
base = ~brk & ~(since <= mins(60)) & ~(until <= mins(60))
first = brk & ~(since <= mins(60))  # 60분 안에 앞선 끊김이 없는 첫 끊김만 사용
ev = np.flatnonzero(first)
# 지종(x28) 안에서의 백분위: 지종 차이와 극단값 영향을 줄임
pct = d.groupby("x28")[sens].rank(pct=True)
pct[brk] = np.nan

def compare(win, n_perm=5000, seed=0, pct=pct):
    r = pct.set_index(d.time).rolling(f"{win}min", closed="left", min_periods=1).mean().to_numpy()
    obs = np.nanmean(r[ev], axis=0)
    # 원형 이동: 끊김 간 간격 구조와 센서 자기상관을 유지한 채 시점만 옮긴다
    shifts = np.random.default_rng(seed).integers(60, len(d) - 60, n_perm)
    null = np.array([np.nanmean(r[(ev + s) % len(d)], axis=0) for s in shifts])
    mu, sd = null.mean(0), null.std(0)
    t = np.abs(obs - mu) / sd
    tn = np.abs(null - mu) / sd
    p = (1 + (tn >= t).sum(0)) / (n_perm + 1)
    p_max = (1 + (tn.max(1)[:, None] >= t).sum(0)) / (n_perm + 1)  # 센서 전체 다중비교 보정(max-T)
    return pd.DataFrame({"백분위_직전": obs, "차이": obs - mu, "T": t, "p": p, "p_보정": p_max}, index=sens)

desc = tm.set_index("열이름")["tag-description(원문)"]
res = {w: compare(w) for w in (10, 30, 60)}
head("끊김 직전 vs 평상시")
print("사용 끊김", len(ev), "/", int(brk.sum()), "| 평상시 행", int(base.sum()))
for w, t in res.items():
    pre = np.zeros(len(d), bool)
    for i in ev:
        pre |= ((d.time >= d.time[i] - mins(w)) & (d.time < d.time[i]) & ~brk).to_numpy()
    top = t.sort_values("T", ascending=False).head(10).copy()
    top.insert(0, "설명", desc[top.index])
    for name, m in (("직전", pre), ("평상", base.to_numpy())):
        q = d.loc[m, top.index].quantile([.25, .5, .75])
        top[f"{name}_중앙값[Q1,Q3]"] = [f"{q.loc[.5, c]:.3g} [{q.loc[.25, c]:.3g}, {q.loc[.75, c]:.3g}]" for c in top.index]
    print(f"\n-- 직전 {w}분 (직전 행 {int(pre.sum())}) / 보정 p<0.05 센서 {int((t.p_보정 < .05).sum())}개, 보정 전 p<0.05 {int((t.p < .05).sum())}개 / {len(sens)}")
    print(top.round(3).to_string())
head("직전 30분 상위 센서의 기간별 재현(직전 백분위 평균, 0.5 근처면 차이 없음)")
r30 = pct.set_index(d.time).rolling("30min", closed="left", min_periods=1).mean().set_axis(d.index)
late = d.time[ev] >= "1999-05-21"
for c in res[30].sort_values("T", ascending=False).index[:4]:
    for nm, idx in (("05-01~20", ev[~late.to_numpy()]), ("05-21~28", ev[late.to_numpy()])):
        v = r30.loc[idx, c].dropna()
        print(c, nm, "n", len(v), "평균", round(v.mean(), 3), "중앙값", round(v.median(), 3), "IQR", v.quantile([.25, .75]).round(3).tolist(), "0.5 초과 비율", round((v > .5).mean(), 3))
x28chg = d.x28.ne(d.x28.shift()) & d.x28.shift().notna()
recent = x28chg.astype(float).set_axis(d.time).rolling("60min", closed="left").max().to_numpy()
print("\n직전 60분 내 지종 변경: 끊김", int(np.nansum(recent[ev])), "/", len(ev), "| 평상시 행 비율", round(float(np.nanmean(recent[base])), 4), "| 지종 변경 총", int(x28chg.sum()))

head("지종별 끊김(행 기준)")
g = d.groupby("x28").y.agg(["size", "sum"])
g["per_1000행"] = (g["sum"] / g["size"] * 1000).round(2)
print(g.to_string())

# --- 6. 조기 예측 라벨과 시간순 분할 ---
head("라벨·분할")
nb = d.time.where(brk).bfill().where(~brk)  # 비끊김 행의 다음 끊김 시각
ahead = (nb - d.time) / mins(1)
for k in (1, 2):
    print(f"k={k}: 앞 {2*k}분 이내 끊김 양성행", int((ahead <= 2 * k).sum()), "| 행 shift 방식 양성", int(d.y.shift(-1).eq(1).sum() if k == 1 else (d.y.shift(-1).eq(1) | d.y.shift(-2).eq(1)).sum()))
model = d[~brk]
y4 = (ahead[~brk] <= 4).astype(int)
for name, lo, hi in (("학습", "1999-05-01", "1999-05-21"), ("검증", "1999-05-21", "1999-05-25"), ("시험", "1999-05-25", "1999-05-30")):
    m = (model.time >= lo) & (model.time < hi)
    mb = brk & (d.time >= lo) & (d.time < hi)
    print(name, lo, "~", hi, "(끝 미포함) 모델행", int(m.sum()), "끊김", int(mb.sum()), "에피소드(60분)", int((first & mb).sum()), "양성행(4분)", int(y4[m].sum()), "x28", sorted(model.x28[m].unique().tolist()))

# --- 7. 민감도·보강 점검 ---
head("민감도: 보정 p (x38 x10 x9 x39)")
top4 = ["x38", "x10", "x9", "x39"]
fixed = pd.concat([d[c] == d[c].min() for c in ("x51", "x32", "x25")], axis=1).any(axis=1)
pct_nf = d[~fixed].groupby("x28")[sens].rank(pct=True).reindex(d.index)  # 행은 남기고 값만 비움(원형 이동 유지)
pct_nf[brk] = np.nan
print("고정 극단값 행", int(fixed.sum()))
for w in (10, 30, 60):
    n = pct.set_index(d.time).rolling(f"{w}min", closed="left", min_periods=1).mean().iloc[ev].notna().sum()
    print(f"{w}분 직전 행이 있는 끊김", int(n.min()), "~", int(n.max()), "/", len(ev))
    print("  기본", res[w].loc[top4, "p_보정"].round(3).to_dict())
    print("  x3(구간 3개 Bonferroni)", (res[w].loc[top4, "p_보정"] * 3).clip(upper=1).round(3).to_dict())
    print("  고정값 행 제외", compare(w, pct=pct_nf).loc[top4, "p_보정"].round(3).to_dict())
    for seed in (1, 2, 3):
        print("  seed", seed, compare(w, seed=seed).loc[top4, "p_보정"].round(3).to_dict())
head("4개 센서 상관(끊김 행 제외)")
for m in ("pearson", "spearman"):
    print(m); print(d.loc[~brk, top4].corr(method=m).round(2).to_string())
head("x51")
mode = d.x51.mode()[0]
print("최빈값", mode, "비율", round((d.x51 == mode).mean(), 3), "행", int((d.x51 == mode).sum()))
spd = ["x50", "x51", "x52", "x53"]
for m in ("pearson", "spearman"):
    print(m, d[spd].corr(method=m)["x51"].round(2).to_dict())
    print(m, "고정 극단값 제외", d.loc[~fixed, spd].corr(method=m)["x51"].round(2).to_dict())
head("지종 96 vs 나머지, 기간별")
t96 = d.groupby([np.where(d.time < "1999-05-21", "05-01~20", "05-21~29"), np.where(d.x28 == 96, "96", "기타")]).y.agg(["size", "sum"])
t96["per_1000행"] = (t96["sum"] / t96["size"] * 1000).round(1)
print(t96.to_string())
print("y=1 행 제거 후 x61=1 행", int(d.x61[~brk].sum()))
