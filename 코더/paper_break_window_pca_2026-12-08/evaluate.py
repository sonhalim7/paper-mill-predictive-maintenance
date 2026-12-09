"""실험 2(PCA T2·SPE)와 실험 1·2 공통 평가. fit_lgbm.py 다음에 실행.
사전 고정 (실험 2):
  입력 = x1~x60 중 x28(지종) 제외 59개. x61·time·y 미사용.
  적합 = 각 run의 학습 구간 중 평상시 행(끊김 앞뒤 60분 제외)만.
  고정 극단값 칸(x25, x32, x51의 분석.md 기록값) = 결측 -> 학습 평상시 평균(z=0). 행은 유지.
  성분 수 = 누적분산 90% 이상이 되는 최소 개수. 문턱 = 학습 평상시 점수의 99% 분위.
평가 고정: 6시간 블록 부트스트랩 2000회, 라벨 원형 이동(앞뒤 30행 제외)."""
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from common import *

SENS = [f"x{i}" for i in range(1, 61) if i != 28]
FROZEN = {"x25": -579.41273, "x32": -608.37293, "x51": -3652.989}

def masked(df):
    x = df[SENS].copy()
    for c, v in FROZEN.items():
        x[c] = x[c].mask(np.isclose(x[c], v, rtol=0, atol=1e-3))
    return x

def pca_scores(df, fit_rows):
    x = masked(df)
    ref = x[fit_rows]
    mu, sd = ref.mean(), ref.std()
    cols = sd.index[sd > 1e-12]
    z = ((x[cols] - mu[cols]) / sd[cols]).fillna(0).to_numpy()
    zr = z[fit_rows.to_numpy()]
    zr0 = zr - zr.mean(0)
    _, s, vt = np.linalg.svd(zr0, full_matrices=False)
    lam = s ** 2 / (len(zr) - 1)
    k = int(np.searchsorted(np.cumsum(lam) / lam.sum(), 0.90) + 1)
    c = z - zr.mean(0)
    t = c @ vt[:k].T
    return {"PCA_T2": (t ** 2 / lam[:k]).sum(1), "PCA_SPE": ((c - t @ vt[:k]) ** 2).sum(1)}, k, len(cols), len(zr)

assert [int(masked(d)[c].isna().sum()) for c in FROZEN] == [192, 192, 166]

# --- PCA ---
pca_rows, info = [], []
for run, (tr, _, evs) in RUNS.items():
    fit_rows = tr & normal
    sc, k, ncol, nfit = pca_scores(d, fit_rows)
    # 누출 점검: 평가 시작 이후의 센서값을 망가뜨려도 학습·평가 전 점수가 그대로
    start = min(d.time[m].min() for m in evs.values())
    bad = d.copy()
    bad.loc[bad.time >= start, SENS] = bad.loc[bad.time >= start, SENS] * 3 + 7
    sc2 = pca_scores(bad, fit_rows)[0]
    for name in sc:
        np.testing.assert_allclose(sc2[name][(d.time < start).to_numpy()], sc[name][(d.time < start).to_numpy()])
    for name, s in sc.items():
        thr = np.quantile(s[fit_rows.to_numpy()], 0.99)
        for per, m in {"학습평상시": fit_rows, **evs}.items():
            info.append(dict(모델=name, run=run, 구간=per, 행=int(m.sum()), 적합행=nfit, 입력열=ncol, 성분수=k, 문턱=thr,
                             문턱초과행=int((s[m] > thr).sum()), 문턱초과율=(s[m] > thr).mean(),
                             고정값_마스크칸=int(masked(d)[m].isna().sum().sum())))
        for per, m in evs.items():
            for h in HORIZONS:
                pca_rows.append(pd.DataFrame(dict(time=d.time[m], 라벨분=h, 모델=name, run=run, 구간=per,
                                                  라벨=LABEL[h][m].astype(int), 점수=s[m], 문턱=thr)))
info = pd.DataFrame(info)
pca_rows = pd.concat(pca_rows)
save("PCA_정보.csv", info)
save("행별점수_PCA.csv", pca_rows)

lg = pd.read_csv(OUT / "행별점수_LGBM.csv", encoding="utf-8-sig", parse_dates=["time"])
assert lg.groupby(["모델", "라벨분", "run", "구간"]).ngroups == 2 * 3 * (3 + 3 * 2), "LGBM 점수 누락"
S = pd.concat([lg, pca_rows], ignore_index=True)

# --- 지표 ---
def hits(alarm, idx, h):
    seen = pd.Series(alarm, index=idx).groupby(next_brk[idx].where(LABEL[h][idx])).max()
    inb = brk & (d.time >= d.time[idx[0]]) & (d.time <= d.time[idx[-1]])
    info_ = pd.DataFrame({"ep": episode[inb].to_numpy(), "first": first[inb].to_numpy()}, index=d.time[inb])
    info_["hit"] = seen.reindex(info_.index)
    f = info_[info_["first"]]
    return (int((info_.hit == 1).sum()), int(info_.hit.notna().sum()), int(info_.groupby("ep").hit.max().eq(1).sum()),
            int(info_.ep.nunique()), int((f.hit == 1).sum()), int(f.hit.notna().sum()))

met, thr_rows, diff, boot = [], [], [], {}
for (model, h, run, per), g in S[S.구간 != "문턱용"].groupby(["모델", "라벨분", "run", "구간"], sort=False):
    idx = d.index[d.time.isin(g.time)]
    yy, p = g.라벨.to_numpy(), g.점수.to_numpy()
    assert (g.time.to_numpy() == d.time[idx].to_numpy()).all() and (yy == LABEL[h][idx].to_numpy()).all()
    ap, roc, base = (v[0] for v in pr_roc(yy, p))
    np.testing.assert_allclose([ap, roc], [average_precision_score(yy, p), roc_auc_score(yy, p)])
    W = block_weights(d.time[idx].reset_index(drop=True), 6)
    bap, broc, bbase = pr_roc(yy, p, W)
    boot[model, h, per] = (ap, roc, bap, broc)
    rolled = np.stack([np.roll(yy, k) for k in range(30, len(yy) - 30)])
    nap, nroc, _ = pr_roc(rolled, p)
    met.append(dict(라벨분=h, 모델=model, 구간=per, 행=len(yy), 양성=int(yy.sum()), 양성비율_PR기준선=base,
                    PR_AUC=ap, PR_하한=ci(bap)[0], PR_상한=ci(bap)[1],
                    리프트=ap / base, 리프트_하한=ci(bap / bbase)[0], 리프트_상한=ci(bap / bbase)[1],
                    ROC_AUC=roc, ROC_하한=ci(broc)[0], ROC_상한=ci(broc)[1],
                    이동기준_PR평균=nap.mean(), 이동기준_리프트95=np.quantile(nap, .95) / base,
                    이동기준_PR_p=(1 + (nap >= ap - 1e-12).sum()) / (1 + len(nap)),
                    이동기준_ROC_p=(1 + (nroc >= roc - 1e-12).sum()) / (1 + len(nroc))))
    if model.startswith("PCA"):
        rules = {"학습평상시99%": (g.문턱.iloc[0], True)}
    else:
        va = S[(S.모델 == model) & (S.라벨분 == h) & (S.run == run) & (S.구간 == "문턱용")]
        pv, yv = va.점수.to_numpy(), va.라벨.to_numpy()
        pr, rc, th = precision_recall_curve(yv, pv)
        rules = {"검증F1최대": (th[np.argmax(2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12))], False),
                 "검증오경보율1%": (np.nextafter(np.quantile(pv[yv == 0], .99), np.inf), False)}
    for rule, (t, strict) in rules.items():
        al = ((p > t) if strict else (p >= t)).astype(int)
        tp, fp = int((al & yy).sum()), int((al & (1 - yy)).sum())
        hh = hits(al, idx, h)
        null = np.array([hits(np.roll(al, k), idx, h) for k in range(30, len(al) - 30, 7)])
        days = len(yy) * 2 / 1440
        prec = tp / al.sum() if al.sum() else np.nan
        with np.errstate(invalid="ignore"):
            bprec = (W * al * yy).sum(1) / (W * al).sum(1)
        thr_rows.append(dict(라벨분=h, 모델=model, 구간=per, 규칙=rule, 문턱=t, 행=len(yy), 알람행=int(al.sum()), TP=tp, 오경보FP=fp,
                             precision=prec, precision_하한=ci(bprec)[0], precision_상한=ci(bprec)[1], precision_리프트=prec / base,
                             recall=tp / yy.sum(), 가동일수=days, 하루당_오경보행=fp / days,
                             감지끊김=hh[0], 평가대상끊김=hh[1], 감지에피소드=hh[2], 전체에피소드=hh[3], 감지첫끊김=hh[4], 평가대상첫끊김=hh[5],
                             이동기준_감지끊김평균=null[:, 0].mean(), 이동기준_p_끊김=(1 + (null[:, 0] >= hh[0]).sum()) / (1 + len(null)),
                             이동기준_감지에피소드평균=null[:, 2].mean(), 이동기준_p_에피소드=(1 + (null[:, 2] >= hh[2]).sum()) / (1 + len(null))))
met, thr_rows = pd.DataFrame(met), pd.DataFrame(thr_rows)
for (model, h, per), (ap, roc, bap, broc) in boot.items():
    if model == "LGBM_파생C3":
        a0, r0, b0, c0 = boot["LGBM_현재값", h, per]
        diff.append(dict(라벨분=h, 구간=per, PR차_C3minus현재=ap - a0, PR차_하한=ci(bap - b0)[0], PR차_상한=ci(bap - b0)[1],
                         ROC차=roc - r0, ROC차_하한=ci(broc - c0)[0], ROC차_상한=ci(broc - c0)[1]))
wf = met[met.구간.str.startswith("WF")].groupby(["라벨분", "모델"], as_index=False).agg(
    구간수=("리프트", "size"), 리프트평균=("리프트", "mean"), 리프트최소=("리프트", "min"), 리프트최대=("리프트", "max"),
    ROC평균=("ROC_AUC", "mean"), ROC최소=("ROC_AUC", "min"), ROC최대=("ROC_AUC", "max"))
for name, df in (("지표.csv", met), ("문턱지표.csv", thr_rows), ("C3minus현재값.csv", pd.DataFrame(diff)), ("walkforward_요약.csv", wf)):
    save(name, df)
check_input()
pd.set_option("display.width", 300)
print(info.round(4).to_csv(index=False))
cols = ["라벨분", "모델", "구간", "행", "양성", "양성비율_PR기준선", "PR_AUC", "PR_하한", "PR_상한", "리프트", "리프트_하한", "리프트_상한", "ROC_AUC", "ROC_하한", "ROC_상한", "이동기준_PR_p", "이동기준_ROC_p"]
print(met[cols].sort_values(["라벨분", "구간", "모델"]).round(4).to_csv(index=False))
cols = ["라벨분", "모델", "구간", "규칙", "알람행", "TP", "precision", "precision_리프트", "하루당_오경보행", "감지끊김", "평가대상끊김", "감지에피소드", "전체에피소드", "이동기준_감지끊김평균", "이동기준_p_끊김", "이동기준_p_에피소드"]
print(thr_rows[cols].sort_values(["라벨분", "구간", "모델"]).round(4).to_csv(index=False))
print(pd.DataFrame(diff).round(4).to_csv(index=False))
print(wf.round(3).to_csv(index=False))
