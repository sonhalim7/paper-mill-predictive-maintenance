"""제지 용지 끊김 LightGBM: (A) x61 포함 / (B) x61 제외 x (원인=같은 시점 y / 예측=직전 4분).
실행: python train_lgbm.py   입력은 읽기만, 결과 CSV는 이 파일 폴더에 저장.
데이터: ProcessMiner, CC BY-NC-SA 4.0 (비상업). 설정은 시험 구간을 보기 전에 고정.
min_data_in_leaf=10 설정은 1차 실행 뒤 추가: 100이면 x61=1(학습 13행)로 분기할 수 없어 A=B가 된다. 두 설정 모두 보고."""
import hashlib, sys
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb, sklearn
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc, precision_recall_curve

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).resolve().parent
IN = OUT.parents[1] / "분석관" / "paper_break_2026-12-08"
CSV = IN / "data_2026-12-08_변경내역.csv"
SEEDS = range(10)
N_BOOT, BLOCK_H = 2000, 6
PARAMS = dict(objective="binary", metric="average_precision", learning_rate=0.01, num_leaves=15,
              min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=1.0, deterministic=True, force_row_wise=True, verbosity=-1)
ROUNDS, STOP = 3000, 200
LEAVES = (100, 10)   # 100=처음 고정한 설정, 10=x61 분기가 가능한 설정

md5 = hashlib.md5(CSV.read_bytes()).hexdigest()
d = pd.read_csv(CSV, encoding="utf-8-sig", parse_dates=["time"])
desc = pd.read_csv(IN / "태그설명.csv", encoding="utf-8-sig").set_index("열이름")["tag-description(원문)"]
assert d.shape == (18398, 63) and d.time.is_monotonic_increasing and d.time.is_unique and not d.isna().any().any()

brk = d.y == 1
mins = pd.Timedelta(minutes=1)
next_brk = d.time.where(brk).bfill()                       # 이 행 이후(자기 포함) 첫 끊김 시각
since = d.time - d.time.where(brk).ffill().shift()         # 앞선 끊김 이후 경과
first = brk & ~(since <= 60 * mins)                        # 60분 에피소드의 첫 끊김
episode = first.cumsum().where(brk)
pre = ~brk & ((next_brk - d.time) <= 4 * mins)
until = next_brk - d.time
normal = ~brk & ~(since <= 60 * mins) & ~(until <= 60 * mins)
assert (brk.sum(), first.sum(), pre.sum(), normal.sum()) == (124, 96, 239, 13772)

def window(lo, hi): return (d.time >= lo) & (d.time < hi)
SPLIT = {"학습": window("1999-05-01", "1999-05-21"), "검증": window("1999-05-21", "1999-05-25"),
         "시험": window("1999-05-25", "1999-05-30")}
TASKS = {"원인": (pd.Series(True, index=d.index), brk.astype(int), next_brk.where(brk)),
         "예측": (~brk, pre.astype(int), next_brk.where(pre))}   # (사용 행, 라벨, 그 라벨이 가리키는 끊김 시각)
FEATS = {"A": [f"x{i}" for i in range(1, 62)], "B": [f"x{i}" for i in range(1, 61)]}

# --- 누출 점검 ---
for f in FEATS.values():
    assert not {"time", "y"} & set(f)
for nm, m in SPLIT.items():  # 라벨이 가리키는 끊김이 다른 구간에 있으면 안 됨
    t = next_brk[m & pre]
    assert t.isin(d.time[m]).all(), f"{nm} 라벨이 구간 경계를 넘음"
for nm, exp_ in zip(SPLIT, [(12861, 161, 84), (2681, 36, 18), (2732, 42, 22)]):
    m = SPLIT[nm]
    assert ((m & ~brk).sum(), (m & pre).sum(), (m & brk).sum()) == exp_
x61_tab = pd.DataFrame([{"구간": n, "행": int(m.sum()), "끊김": int(brk[m].sum()), "x61=1": int(d.x61[m].sum()),
                         "x61=1이면서 끊김": int((d.x61[m] * d.y[m]).sum())} for n, m in SPLIT.items()])

def fit(task, feats, tr, va, seed, leaf):
    rows, y, _ = TASKS[task]
    tr, va = tr & rows, va & rows
    dtr = lgb.Dataset(d.loc[tr, feats], y[tr], categorical_feature=["x28"], free_raw_data=False)
    dva = lgb.Dataset(d.loc[va, feats], y[va], reference=dtr)
    return lgb.train({**PARAMS, "min_data_in_leaf": leaf, "seed": seed}, dtr, ROUNDS, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(STOP, verbose=False)])

def alarms_hit(alarm, task, idx):
    """idx 행(한 구간)의 알람 -> (감지 끊김, 평가가능 끊김, 감지 에피소드, 전체 에피소드, 감지 첫끊김, 평가가능 첫끊김)"""
    target = TASKS[task][2].loc[idx]
    seen = pd.Series(alarm, index=target.index).groupby(target).max()   # 끊김 시각별 알람 여부
    info = pd.DataFrame({"ep": episode[brk].to_numpy(), "first": first[brk].to_numpy()}, index=d.time[brk])
    info = info.loc[info.index.isin(d.time.loc[idx.min():idx.max()])]
    info["hit"] = seen.reindex(info.index)                              # NaN = 직전 4분 행이 없음
    f = info[info["first"]]
    return (int((info.hit == 1).sum()), int(info.hit.notna().sum()),
            int(info.groupby("ep").hit.max().eq(1).sum()), int(info.ep.nunique()),
            int((f.hit == 1).sum()), int(f.hit.notna().sum()))

def boot_idx(idx, seed=0):
    block = ((d.time[idx] - d.time[idx[0]]) // pd.Timedelta(hours=BLOCK_H)).to_numpy()
    groups = [np.flatnonzero(block == b) for b in np.unique(block)]
    rng = np.random.default_rng(seed)
    return [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(N_BOOT)], len(groups)

def ci(v): return np.nanpercentile(v, [2.5, 97.5])

metrics, thr_rows, seed_rows, imp_rows, scores, boot_store = [], [], [], [], {}, {}
score_tables = []
for leaf in LEAVES:
    for task, (rows, y, _) in TASKS.items():
        for exp, feats in FEATS.items():
            idx = {n: d.index[m & rows] for n, m in SPLIT.items()}
            preds = {n: [] for n in SPLIT}
            gains, shap_tr, shap_te, shap_pos, iters = [], [], [], [], []
            for s in SEEDS:
                bst = fit(task, feats, SPLIT["학습"], SPLIT["검증"], s, leaf)
                it = bst.best_iteration
                iters.append(it)
                for n in SPLIT:
                    preds[n].append(bst.predict(d.loc[idx[n], feats], num_iteration=it))
                g = bst.feature_importance("gain", iteration=it)
                gains.append(g / g.sum() if g.sum() else g)
                allc = bst.predict(d.loc[rows, feats], num_iteration=it, pred_contrib=True)[:, :-1]  # 로그오즈 단위
                c = pd.DataFrame(allc, index=d.index[rows], columns=feats)
                shap_tr.append(c.loc[idx["학습"]].abs().mean())
                shap_te.append(c.loc[idx["시험"]].abs().mean())
                shap_pos.append(c.loc[idx["학습"]][y[idx["학습"]] == 1].mean())
                for n in ("검증", "시험"):
                    seed_rows.append(dict(leaf=leaf, 과제=task, 실험=exp, seed=s, 구간=n, 트리수=it,
                                          PR_AUC=ap(y[idx[n]], preds[n][-1]), ROC_AUC=auc(y[idx[n]], preds[n][-1])))
            ens = {n: np.mean(preds[n], axis=0) for n in SPLIT}      # 대표 점수 = 10 seed 평균
            scores[leaf, task, exp] = ens
            for n in SPLIT:
                score_tables.append(pd.DataFrame(dict(time=d.time[idx[n]], leaf=leaf, 과제=task, 실험=exp, 구간=n,
                                                      라벨=y[idx[n]], x61=d.x61[idx[n]], 점수=ens[n])))
            imp = pd.DataFrame(dict(leaf=leaf, 과제=task, 실험=exp, 센서=feats, 설명=desc[feats].to_numpy(),
                                    gain비중=np.mean(gains, 0), gain비중_seed_std=np.std(gains, 0, ddof=1),
                                    SHAP_평균절댓값_학습=np.mean(shap_tr, 0), SHAP_평균절댓값_시험=np.mean(shap_te, 0),
                                    SHAP_평균_학습양성행=np.mean(shap_pos, 0)))
            imp["SHAP순위_학습"] = imp.SHAP_평균절댓값_학습.rank(ascending=False, method="min").astype(int)
            imp_rows.append(imp.sort_values("SHAP순위_학습"))

            for n in ("검증", "시험"):
                yy, p = y[idx[n]].to_numpy(), ens[n]
                bi, n_blocks = boot_idx(idx[n])
                bi = [b for b in bi if 0 < yy[b].sum() < len(b)]
                bp = np.array([ap(yy[b], p[b]) for b in bi]); br = np.array([auc(yy[b], p[b]) for b in bi])
                boot_store[leaf, task, exp, n] = (bp, br)
                shifts = range(30, len(yy) - 30)                      # 라벨 원형 이동 기준선(앞뒤 60분 이내 제외)
                np_ = np.array([ap(np.roll(yy, k), p) for k in shifts]); nr = np.array([auc(np.roll(yy, k), p) for k in shifts])
                sd = pd.DataFrame([r for r in seed_rows if r["leaf"] == leaf and r["과제"] == task and r["실험"] == exp and r["구간"] == n])
                obs_p, obs_r = ap(yy, p), auc(yy, p)
                metrics.append(dict(
                    leaf=leaf, 과제=task, 실험=exp, 구간=n, 입력열수=len(feats), 행=len(yy), 양성=int(yy.sum()), 양성비율_PR기준선=yy.mean(),
                    PR_AUC=obs_p, PR_하한=ci(bp)[0], PR_상한=ci(bp)[1], ROC_AUC=obs_r, ROC_하한=ci(br)[0], ROC_상한=ci(br)[1],
                    PR_seed평균=sd.PR_AUC.mean(), PR_seed_std=sd.PR_AUC.std(), PR_seed최소=sd.PR_AUC.min(), PR_seed최대=sd.PR_AUC.max(),
                    ROC_seed최소=sd.ROC_AUC.min(), ROC_seed최대=sd.ROC_AUC.max(),
                    이동기준_PR평균=np_.mean(), 이동기준_PR95=np.quantile(np_, .95), 이동기준_PR_p=(1 + (np_ >= obs_p).sum()) / (1 + len(np_)),
                    이동기준_ROC평균=nr.mean(), 이동기준_ROC_p=(1 + (nr >= obs_r).sum()) / (1 + len(nr)),
                    트리수_seed별=" ".join(map(str, iters)), 부트스트랩블록=n_blocks))

            # 문턱은 검증 구간에서만 정한다
            yv, pv = y[idx["검증"]].to_numpy(), ens["검증"]
            pr, rc, th = precision_recall_curve(yv, pv)
            f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
            rules = {"검증F1최대": th[np.argmax(f1)],
                     "검증오경보율1%": np.nextafter(np.quantile(pv[yv == 0], .99), np.inf)}
            for rule, t in rules.items():
                for n in ("검증", "시험"):
                    yy, al = y[idx[n]].to_numpy(), (ens[n] >= t).astype(int)
                    tp, fp = int((al & yy).sum()), int((al & (1 - yy)).sum())
                    bi, _ = boot_idx(idx[n])
                    bprec = [yy[b][al[b] == 1].mean() if al[b].any() else np.nan for b in bi]
                    brec = [al[b][yy[b] == 1].mean() if yy[b].any() else np.nan for b in bi]
                    h = alarms_hit(al, task, idx[n])
                    null = np.array([alarms_hit(np.roll(al, k), task, idx[n]) for k in range(30, len(al) - 30, 7)])
                    days = len(yy) * 2 / 1440
                    thr_rows.append(dict(
                        leaf=leaf, 과제=task, 실험=exp, 규칙=rule, 문턱=t, 구간=n, 행=len(yy), 알람행=int(al.sum()),
                        TP=tp, 오경보FP=fp, FN=int(yy.sum()) - tp, TN=len(yy) - int(yy.sum()) - fp, 음성행=len(yy) - int(yy.sum()),
                        precision=tp / al.sum() if al.sum() else np.nan, precision_하한=ci(bprec)[0], precision_상한=ci(bprec)[1],
                        recall=tp / yy.sum(), recall_하한=ci(brec)[0], recall_상한=ci(brec)[1],
                        가동일수=days, 가동1일당_오경보행=fp / days,
                        감지끊김=h[0], 평가가능끊김=h[1], 감지에피소드=h[2], 전체에피소드=h[3], 감지첫끊김=h[4], 평가가능첫끊김=h[5],
                        이동기준_감지끊김평균=null[:, 0].mean(), 이동기준_감지에피소드평균=null[:, 2].mean(),
                        이동기준_p_에피소드=(1 + (null[:, 2] >= h[2]).sum()) / (1 + len(null))))
            print("완료", leaf, task, exp, "트리수", iters, flush=True)

# --- A - B 짝지은 차이 ---
ab = []
for leaf, task in ((l, t) for l in LEAVES for t in TASKS):
    for n in ("검증", "시험"):
        a, b = scores[leaf, task, "A"][n], scores[leaf, task, "B"][n]
        yy = TASKS[task][1][SPLIT[n] & TASKS[task][0]].to_numpy()
        dp = boot_store[leaf, task, "A", n][0] - boot_store[leaf, task, "B", n][0]  # 같은 seed로 뽑은 블록이라 짝지어짐
        dr = boot_store[leaf, task, "A", n][1] - boot_store[leaf, task, "B", n][1]
        ab.append(dict(leaf=leaf, 과제=task, 구간=n, 점수최대차이=np.abs(a - b).max(),
                       PR_A_minus_B=ap(yy, a) - ap(yy, b), PR차_하한=ci(dp)[0], PR차_상한=ci(dp)[1],
                       ROC_A_minus_B=auc(yy, a) - auc(yy, b), ROC차_하한=ci(dr)[0], ROC차_상한=ci(dr)[1]))

# --- walk-forward (학습+검증 05-01~24 안에서만) ---
wf = []
for leaf, (task, (rows, y, _)) in ((l, t) for l in LEAVES for t in TASKS.items()):
    for exp, feats in FEATS.items():
        for v, e, end in (("09", "13", "17"), ("13", "17", "21"), ("17", "21", "25")):
            tr, va, ev = window("1999-05-01", f"1999-05-{v}"), window(f"1999-05-{v}", f"1999-05-{e}"), window(f"1999-05-{e}", f"1999-05-{end}")
            ms = [fit(task, feats, tr, va, s, leaf) for s in SEEDS]
            p = np.mean([m.predict(d.loc[ev & rows, feats], num_iteration=m.best_iteration) for m in ms], axis=0)
            yy = y[ev & rows]
            wf.append(dict(leaf=leaf, 과제=task, 실험=exp, 학습=f"05-01~05-{int(v)-1:02d}", 조기종료=f"05-{v}~05-{int(e)-1:02d}",
                           평가=f"05-{e}~05-{int(end)-1:02d}", 평가행=len(yy), 양성=int(yy.sum()), 양성비율=yy.mean(),
                           PR_AUC=ap(yy, p), ROC_AUC=auc(yy, p),
                           트리수_중앙값=np.median([m.best_iteration for m in ms])))

# --- z-score / IQR (전 기간 18,398행 기술통계. 모델 입력 아님. 값 변경·행 삭제 없음) ---
sens = [c for c in FEATS["B"] if c != "x28"]
X = d[sens]
q1, med, q3 = X.quantile(.25), X.quantile(.5), X.quantile(.75)
iqr, mean, std = q3 - q1, X.mean(), X.std()
Z = (X - mean) / std
out_z = Z.abs() > 3
out_i = X.lt(q1 - 1.5 * iqr) | X.gt(q3 + 1.5 * iqr)
stat = pd.DataFrame(dict(센서=sens, 설명=desc[sens].to_numpy(), n=len(d), 평균=mean, std=std, median=med, Q1=q1, Q3=q3, IQR=iqr,
                         IQR하한=q1 - 1.5 * iqr, IQR상한=q3 + 1.5 * iqr))
for nm, m in (("z3", out_z), ("IQR", out_i)):
    stat[f"{nm}_확인후보행"] = m.sum()
    stat[f"{nm}_그중_끊김행"] = m[brk].sum()
    stat[f"{nm}_그중_끊김아닌행"] = m[~brk].sum()
    stat[f"{nm}_그중_직전4분행"] = m[pre].sum()
    stat[f"{nm}_직전비율(직전/끊김아닌후보)"] = m[pre].sum() / m[~brk].sum().replace(0, np.nan)
stat["직전비율_전체기준선(239/18274)"] = pre.sum() / (~brk).sum()

imp = pd.concat(imp_rows, ignore_index=True)
base_imp = imp[(imp.leaf == 100) & (imp.실험 == "B")]
top = list(dict.fromkeys(s for t in TASKS for s in base_imp[base_imp.과제 == t].head(10).센서 if s in sens))
cmp_rows = []
for c in top:
    for nm, m in (("평상시", normal), ("직전4분", pre), ("끊김행", brk)):
        v = d.loc[m, c]
        cmp_rows.append(dict(센서=c, 설명=desc[c],
                             원인B_SHAP순위=int(base_imp[(base_imp.과제 == "원인") & (base_imp.센서 == c)].SHAP순위_학습.iloc[0]),
                             예측B_SHAP순위=int(base_imp[(base_imp.과제 == "예측") & (base_imp.센서 == c)].SHAP순위_학습.iloc[0]),
                             구간=nm, n=len(v), 원값_중앙값=v.median(), 원값_Q1=v.quantile(.25), 원값_Q3=v.quantile(.75),
                             z_평균=Z.loc[m, c].mean(), z_std=Z.loc[m, c].std(), z_중앙값=Z.loc[m, c].median(),
                             z_Q1=Z.loc[m, c].quantile(.25), z_Q3=Z.loc[m, c].quantile(.75),
                             IQR단위_중앙값차=(v.median() - med[c]) / iqr[c] if iqr[c] else np.nan,
                             z3_행=int(out_z.loc[m, c].sum()), z3_비율=out_z.loc[m, c].mean(),
                             IQR밖_행=int(out_i.loc[m, c].sum()), IQR밖_비율=out_i.loc[m, c].mean()))

def save(name, df): df.to_csv(OUT / name, index=False, encoding="utf-8-sig")
M, T, AB, WF = map(pd.DataFrame, (metrics, thr_rows, ab, wf))
save("지표.csv", M); save("문턱지표.csv", T); save("AB차이.csv", AB); save("walkforward.csv", WF)
save("seed별.csv", pd.DataFrame(seed_rows)); save("중요도_SHAP.csv", imp); save("행별점수.csv", pd.concat(score_tables))
save("x61_구간별.csv", x61_tab); save("zscore_IQR_센서별.csv", stat); save("zscore_IQR_상위센서비교.csv", pd.DataFrame(cmp_rows))
assert hashlib.md5(CSV.read_bytes()).hexdigest() == md5, "입력 파일이 바뀜"

pd.set_option("display.width", 250)
print("버전", sys.version.split()[0], "lightgbm", lgb.__version__, "numpy", np.__version__, "pandas", pd.__version__, "sklearn", sklearn.__version__)
print("입력 md5", md5)
for title, df in (("x61", x61_tab), ("지표", M), ("문턱", T), ("A-B", AB), ("WF", WF)):
    print(f"\n== {title} ==\n" + df.round(4).to_csv(index=False))
for (l, t, e), g in imp.groupby(["leaf", "과제", "실험"]):
    print(f"\n== 중요도 leaf{l} {t} {e} ==\n" + g.head(10).drop(columns=["leaf", "과제", "실험", "설명"]).round(4).to_csv(index=False))
    if e == "A": print(g[g.센서 == "x61"].round(4).to_csv(index=False, header=False))
print("IQR=0 센서", stat.센서[stat.IQR == 0].tolist())
for k in ("z3", "IQR"):
    c, p, nb = stat[f"{k}_확인후보행"].sum(), stat[f"{k}_그중_직전4분행"].sum(), stat[f"{k}_그중_끊김아닌행"].sum()
    print(k, "센서x행 칸", int(c), "직전", int(p), "/ 끊김아닌", int(nb), p / nb,
          "| 한 센서라도 후보인 행", int((out_z if k == "z3" else out_i).any(axis=1).sum()))
print(stat.sort_values("z3_확인후보행", ascending=False).head(10)[["센서", "z3_확인후보행", "z3_그중_끊김행", "z3_그중_직전4분행", "IQR_확인후보행", "IQR_그중_끊김행", "IQR_그중_직전4분행"]].to_csv(index=False))
print(pd.DataFrame(cmp_rows)[["센서", "구간", "n", "z_평균", "z_중앙값", "원값_중앙값", "z3_행", "z3_비율", "IQR밖_행", "IQR밖_비율"]].round(3).to_csv(index=False))
