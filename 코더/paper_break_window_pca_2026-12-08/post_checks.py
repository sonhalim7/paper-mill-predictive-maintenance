"""사후 확인(결과를 본 뒤 추가, 튜닝 없음): (1) PCA 문턱 초과가 큰 이유 (2) 새 LGBM 알람이 재가동 직후에 몰리는지.
evaluate.py 다음에 실행."""
import numpy as np, pandas as pd
from common import *

x = d[[f"x{i}" for i in range(1, 61) if i != 28]].copy()
for c, v in {"x25": -579.41273, "x32": -608.37293, "x51": -3652.989}.items():
    x[c] = x[c].mask(np.isclose(x[c], v, rtol=0, atol=1e-3))
drift = []
for run, (tr, _, evs) in RUNS.items():
    fit = tr & normal
    mu, sd = x[fit].mean(), x[fit].std()
    for name, m in evs.items():
        top = ((x[m] - mu) / sd).abs().median().sort_values(ascending=False).head(3)
        drift += [dict(run=run, 구간=name, 센서=c, 절대z_중앙값=v, 학습평상시_중앙값=x[fit][c].median(),
                       학습평상시_std=sd[c], 평가_중앙값=x[m][c].median()) for c, v in top.items()]
save("PCA_이동센서.csv", pd.DataFrame(drift))

gap = d.time.diff() >= 10 * mins
near = (d.time - d.time.where(gap).ffill()) < 60 * mins
S = pd.read_csv(OUT / "행별점수_LGBM.csv", encoding="utf-8-sig", parse_dates=["time"])
T = pd.read_csv(OUT / "문턱지표.csv", encoding="utf-8-sig")
rows = []
for r in T[T.모델.str.startswith("LGBM") & T.구간.isin(["검증", "시험"])].itertuples():
    g = S[(S.모델 == r.모델) & (S.라벨분 == r.라벨분) & (S.run == "main") & (S.구간 == r.구간)]
    al = g.점수.to_numpy() >= r.문턱
    n = near[d.time.isin(g.time)].to_numpy()
    yy = g.라벨.to_numpy()
    assert al.sum() == r.알람행
    rows.append(dict(라벨분=r.라벨분, 모델=r.모델, 구간=r.구간, 규칙=r.규칙, 알람행=int(al.sum()), 직후60분_행비중=n.mean(),
                     직후_알람=int((al & n).sum()), 직후_TP=int((al & n & (yy == 1)).sum()), 그밖_알람=int((al & ~n).sum()),
                     그밖_TP=int((al & ~n & (yy == 1)).sum()), 알람_날짜수=g.time[al].dt.date.nunique()))
rows = pd.DataFrame(rows)
save("알람_직후_라벨별.csv", rows)
check_input()
print(pd.DataFrame(drift).round(3).to_csv(index=False))
print(rows.round(3).to_csv(index=False))
