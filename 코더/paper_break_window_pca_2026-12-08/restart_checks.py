"""실험 3(재가동 직후), 점검 (a) 공백 겹침·알람 precision, 점검 (b) 고정 극단값.
사전 고정 (실험 3): 공백 = 직전 기록과 10분 이상. 직후 = 재가동 첫 행부터 30분 미만, 60분 미만(둘 다).
  끊김후 = 공백 앞 마지막 행이 y=1, 기타 = 그 밖. 비교 대상 '그 밖' = 어느 직후에도 안 드는 행.
  신뢰구간 = 날짜 블록 부트스트랩 2000회, 우연 비교 = 끊김 열의 원형 이동(앞뒤 30행 제외).
점검 (a)는 같은 계산을 '2분 초과 공백, 직후 30분'(외부 의견·앞 실험 정의)으로 한다."""
import numpy as np, pandas as pd
from common import *

dt = d.time.diff()
GAPS = {">2분": dt > 2 * mins, ">=10분": dt >= 10 * mins}

def category(gap, w):
    el = d.time - d.time.where(gap).ffill()
    prev = d.y.shift().where(gap).ffill()
    near = el < w * mins
    return pd.Series(np.select([near & (prev == 1), near], ["끊김후", "기타"], "그 밖"), index=d.index)

PERIODS = {"전체": d.time >= day(1), "학습": (d.time < day(21)), "검증": (d.time >= day(21)) & (d.time < day(25)), "시험": d.time >= day(25)}
elig = ~(since <= 60 * mins)                       # 새 에피소드가 시작될 수 있는 행(앞 끊김 60분 초과)
assert int(brk.sum()) == 124 and int(first.sum()) == 96 and not (first & ~elig).any()

def shifted_counts(cat, ev):
    """k칸 원형 이동한 ev와 cat의 겹침 수 (모든 k)."""
    return np.rint(np.fft.irfft(np.fft.rfft(cat) * np.conj(np.fft.rfft(ev)), len(cat)))

rate_rows = []
for gname, w in ((">=10분", 30), (">=10분", 60), (">2분", 30)):
    cat = category(GAPS[gname], w)
    for per, pm in PERIODS.items():
        c = cat[pm].to_numpy()
        day_id = d.time[pm].dt.day.to_numpy()
        days, inv = np.unique(day_id, return_inverse=True)
        rng = np.random.default_rng(0)
        Wt = np.stack([np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days)) for _ in range(2000)])[:, inv]
        rest = (c == "그 밖").astype(float)
        for basis, ev, risk in (("전체 끊김", brk[pm].to_numpy().astype(float), np.ones(pm.sum())),
                                ("에피소드 첫 끊김", first[pm].to_numpy().astype(float), elig[pm].to_numpy().astype(float))):
            not_first = ~GAPS[gname][pm].to_numpy()          # 사후 추가: '기타' 공백은 첫 행 자체가 y=1이라 따로 본다
            for name, m in (("끊김후", c == "끊김후"), ("기타", c == "기타"), ("직후 전체", c != "그 밖"), ("그 밖", c == "그 밖"),
                            ("직후(재가동 첫 행 제외, 사후)", (c != "그 밖") & not_first), ("기타(재가동 첫 행 제외, 사후)", (c == "기타") & not_first)):
                m = m.astype(float)
                n, k = (m * risk).sum(), (m * ev).sum()
                n0, k0 = (rest * risk).sum(), (rest * ev).sum()
                with np.errstate(invalid="ignore", divide="ignore"):
                    rate, rate0 = k / n, k0 / n0
                    br = (Wt @ (m * ev)) / (Wt @ (m * risk))
                    br0 = (Wt @ (rest * ev)) / (Wt @ (rest * risk))
                    ratio_b = br / br0
                    nk, nn = shifted_counts(m, ev), shifted_counts(m, risk)
                    nk0, nn0 = shifted_counts(rest, ev), shifted_counts(rest, risk)
                    null = ((nk / nn) / (nk0 / nn0))[30:len(m) - 30]
                obs = rate / rate0
                ok = ~np.isnan(null)
                p_hi = (1 + (null[ok] >= obs - 1e-12).sum()) / (1 + ok.sum())
                p_lo = (1 + (null[ok] <= obs + 1e-12).sum()) / (1 + ok.sum())
                starts = GAPS[gname][pm].to_numpy() & (m > 0)       # '첫 행 제외' 구분은 0이 된다
                rate_rows.append(dict(공백기준=gname, 직후분=w, 기간=per, 기준=basis, 구분=name, 재가동수=int(starts.sum()) if name != "그 밖" else np.nan,
                                      위험행=int(n), 끊김수=int(k), 천행당=1000 * rate,
                                      천행당_하한=1000 * ci(br)[0] if n else np.nan, 천행당_상한=1000 * ci(br)[1] if n else np.nan,
                                      비율_대_그밖=obs, 비율_하한=ci(ratio_b)[0] if n else np.nan, 비율_상한=ci(ratio_b)[1] if n else np.nan,
                                      이동기준_p_양측=min(1.0, 2 * min(p_hi, p_lo)) if n and name != "그 밖" else np.nan))
rates = pd.DataFrame(rate_rows)
save("재가동_발생률.csv", rates)

# --- (a) 공백과 y=1·4분 양성 겹침 ---
other = GAPS[">2분"] & (d.y.shift() == 0)
assert int(other.sum()) == 4 and brk[other].all()           # 끊김과 무관해 보인 공백 4개는 모두 첫 기록이 y=1
overlap = []
for gname, gap in GAPS.items():
    before = gap.shift(-1, fill_value=False).astype(bool)      # 공백 바로 앞 행
    cat = category(gap, 30)
    crosses = pd.Series(False, index=d.index)
    gap_no = gap.cumsum()
    crosses[LABEL[4]] = gap_no[LABEL[4]].to_numpy() != gap_no.groupby(next_brk).transform("max")[LABEL[4]].to_numpy()
    overlap.append(dict(공백기준=gname, 공백수=int(gap.sum()), 앞행이_y1=int((before & brk).sum()), 앞행이_4분양성=int((before & LABEL[4]).sum()),
                        앞행이_그외=int((before & ~brk & ~LABEL[4]).sum()), y1중_뒤에공백=int((before & brk).sum()), y1전체=int(brk.sum()),
                        양성4분중_끊김까지_공백낌=int(crosses.sum()), 직후30분_y0행=int(((cat != "그 밖") & ~brk).sum()),
                        직후30분_4분양성=int(((cat != "그 밖") & LABEL[4]).sum()), 직후30분_y1=int(((cat != "그 밖") & brk).sum()),
                        양성4분전체=int(LABEL[4].sum()), y0행전체=int((~brk).sum())))
overlap = pd.DataFrame(overlap)
save("공백_겹침.csv", overlap)

# --- (a) 앞 실험 저장 점수의 알람을 직후/그 밖으로 ---
old_f = pd.read_csv(FEAT / "행별점수.csv", encoding="utf-8-sig", parse_dates=["time"])
old_t = pd.read_csv(FEAT / "문턱지표.csv", encoding="utf-8-sig")
alarm_rows, strat = [], []
for (model, per), g in old_f.groupby(["모델", "구간"], sort=False):
    idx = d.index[d.time.isin(g.time)]
    yy, p = g.라벨.to_numpy(), g.점수.to_numpy()
    assert (yy == LABEL[4][idx].to_numpy()).all()
    for gname, w in ((">2분", 30), (">=10분", 30), (">=10분", 60)):
        c = category(GAPS[gname], w)[idx].to_numpy()
        near = c != "그 밖"
        for part, m in (("전체", np.ones(len(c), bool)), ("직후", near), ("그 밖", ~near)):
            ap, roc, base = (v[0] for v in pr_roc(yy[m], p[m]))
            strat.append(dict(모델=model, 구간=per, 공백기준=gname, 직후분=w, 부분=part, 행=int(m.sum()), 양성=int(yy[m].sum()),
                              양성비율=base, PR_AUC=ap, 리프트=ap / base, ROC_AUC=roc))
        ap, roc, base = (v[0] for v in pr_roc(yy, near.astype(float)))
        strat.append(dict(모델="지표만(직후=1)", 구간=per, 공백기준=gname, 직후분=w, 부분="전체", 행=len(yy), 양성=int(yy.sum()),
                          양성비율=base, PR_AUC=ap, 리프트=ap / base, ROC_AUC=roc))
        for _, r in old_t[(old_t.모델 == model) & (old_t.구간 == per)].iterrows():
            al = p >= r.문턱
            assert al.sum() == r.알람행, "저장된 문턱 결과와 알람 수가 다름"
            share = shifted_counts(near.astype(float), al.astype(float))[30:len(al) - 30]
            for part, m in (("끊김후", c == "끊김후"), ("기타", c == "기타"), ("직후", near), ("그 밖", ~near)):
                alarm_rows.append(dict(모델=model, 구간=per, 규칙=r.규칙, 공백기준=gname, 직후분=w, 부분=part,
                                       행=int(m.sum()), 행비중=m.mean(), 알람행=int((al & m).sum()),
                                       알람비중=(al & m).sum() / al.sum() if al.sum() else np.nan,
                                       알람률=al[m].mean() if m.any() else np.nan, TP=int((al & m & (yy == 1)).sum()),
                                       precision=yy[al & m].mean() if (al & m).any() else np.nan,
                                       양성=int(yy[m].sum()), 양성비율=yy[m].mean() if m.any() else np.nan,
                                       이동기준_p_직후알람많음=(1 + (share >= (al & near).sum()).sum()) / (1 + len(share)) if part == "직후" else np.nan))
alarm_rows, strat = pd.DataFrame(alarm_rows), pd.DataFrame(strat)
save("알람_직후분해.csv", alarm_rows)
save("점수_직후층화.csv", strat)

# --- (b) 고정 극단값 ---
train_all = d.time < day(21)                        # 규칙은 학습 구간 기록에서만 정한다(라벨 미사용)
rule = []
for c in ("x25", "x32", "x51"):
    v = d.loc[train_all, c].min()
    nxt = d.loc[train_all & (d[c] > v), c].min()
    rule.append(dict(열=c, 고정값=v, 학습_고정값행=int((d.loc[train_all, c] == v).sum()), 학습_다음최솟값=nxt, 범위문턱=(v + nxt) / 2))
rule = pd.DataFrame(rule)
R1 = pd.DataFrame({r.열: np.isclose(d[r.열], r.고정값, rtol=0, atol=1e-3) for r in rule.itertuples()})
R2 = pd.DataFrame({r.열: d[r.열] < r.범위문턱 for r in rule.itertuples()})
for per, pm in PERIODS.items():
    rule[f"R1_{per}"] = R1[pm].sum().reindex(rule.열).to_numpy()
    rule[f"R2_{per}"] = R2[pm].sum().reindex(rule.열).to_numpy()
save("고정값_규칙.csv", rule)

flag = R1.any(axis=1)
combo = R1.value_counts().rename("행").reset_index()
run_id = (flag != flag.shift()).cumsum()
after2 = category(GAPS[">2분"], 30) != "그 밖"
runs = []
for _, g in d[flag].groupby(run_id[flag]):
    i, j = g.index[0], g.index[-1]
    runs.append(dict(시작=g.time.iloc[0], 끝=g.time.iloc[-1], 행=len(g), 경과분=(g.time.iloc[-1] - g.time.iloc[0]) / mins,
                     내부공백수=int(GAPS[">2분"][i + 1:j + 1].sum()), 지종=" ".join(map(str, sorted(g.x28.unique()))),
                     열=" ".join(c for c in R1 if R1.loc[g.index, c].any()), x51행=int(R1.x51[g.index].sum()),
                     시작이_공백직후첫행=bool(GAPS[">2분"][i]), 시작전_분=dt[i] / mins, 직전행_y=int(d.y[i - 1]) if i else -1,
                     끝다음행_y=int(d.y[j + 1]) if j + 1 < len(d) else -1,
                     끝다음까지_분=dt[j + 1] / mins if j + 1 < len(d) else np.nan))
runs = pd.DataFrame(runs)
save("고정값_연속구간.csv", runs)
dist = []
for kind, key in (("날짜", d.time.dt.day), ("시각(2시간)", d.time.dt.hour // 2 * 2), ("지종", d.x28), ("공백직후30분", after2),
                  ("끊김y", d.y), ("4분양성", LABEL[4]), ("30분양성", LABEL[30]), ("평상시", normal)):
    for v, g in flag.groupby(key):
        dist.append(dict(구분=kind, 값=v, 전체행=len(g), 고정값행=int(g.sum()), 고정값비율=g.mean()))
dist = pd.DataFrame(dist)
save("고정값_분포.csv", dist)
check_input()

pd.set_option("display.width", 300)
for title, df in (("발생률", rates[(rates.기간 == "전체") | ((rates.구분 == "직후 전체") & (rates.기준 == "전체 끊김"))]), ("겹침", overlap),
                  ("알람", alarm_rows[alarm_rows.모델.str.startswith("선택")]), ("층화", strat), ("규칙", rule), ("조합", combo),
                  ("연속구간", runs), ("분포", dist[dist.구분 != "날짜"]), ("날짜", dist[(dist.구분 == "날짜") & (dist.고정값행 > 0)])):
    print(f"\n== {title} ==\n" + df.round(4).to_csv(index=False))
