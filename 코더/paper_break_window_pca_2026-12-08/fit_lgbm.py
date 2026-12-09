"""실험 1 학습. 사전 고정: 라벨 4·10·30분 x {현재값, 파생 C3} x {main, walk-forward 3}, leaf 100, seed 0·1 평균.
파라미터·파생변수는 features_lgbm.py 그대로. 결과 점수만 저장(평가는 evaluate.py)."""
import ast, time as clock
import numpy as np, pandas as pd, lightgbm as lgb
from common import *

t0 = clock.time()
# features_lgbm.py는 import하면 전체가 실행되므로 derive()와 설정값만 꺼내 쓴다
src = ast.parse((FEAT / "features_lgbm.py").read_text(encoding="utf-8"))
keep = [n for n in src.body if (isinstance(n, ast.FunctionDef) and n.name == "derive")
        or (isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("LAGS", "PARAMS"))]
ns = {"pd": pd, "np": np}
exec(compile(ast.Module(keep, []), "features_lgbm", "exec"), ns)
CUR = [f"x{i}" for i in range(1, 61)]
ns["SENS"] = [c for c in CUR if c != "x28"]
derive, PARAMS = ns["derive"], ns["PARAMS"]

F = derive(d)
part = derive(d.iloc[:7000])             # 누출 점검: 미래를 잘라도 과거 특징이 같다
for k in F:
    np.testing.assert_allclose(part[k].to_numpy(), F[k].iloc[:7000].to_numpy(), rtol=0, atol=1e-8, equal_nan=True)
X = pd.concat([d[CUR]] + [F[k] for k in "dmsg"], axis=1)
COLS = {"LGBM_현재값": CUR, "LGBM_파생C3": CUR + [c for k in "dmsg" for c in F[k].columns]}
assert len(COLS["LGBM_파생C3"]) == 593 and not {"time", "y", "x61"} & set(X.columns) and X.columns.is_unique

rows, trees = [], []
for model, cols in COLS.items():
    for h in HORIZONS:
        y = LABEL[h].astype(int)
        for run, (tr, va, evs) in RUNS.items():
            ms = []
            for s in (0, 1):
                dtr = lgb.Dataset(X.loc[tr, cols], y[tr], categorical_feature=["x28"])
                dva = lgb.Dataset(X.loc[va, cols], y[va], reference=dtr)
                ms.append(lgb.train({**PARAMS, "min_data_in_leaf": 100, "seed": s}, dtr, 3000, valid_sets=[dva],
                                    callbacks=[lgb.early_stopping(200, verbose=False)]))
            for name, m in {"문턱용": va, **evs}.items():
                p = np.mean([b.predict(X.loc[m, cols], num_iteration=b.best_iteration) for b in ms], axis=0)
                rows.append(pd.DataFrame(dict(time=d.time[m], 라벨분=h, 모델=model, run=run, 구간=name, 라벨=y[m], 점수=p)))
            trees.append(dict(모델=model, 라벨분=h, run=run, 트리수_seed0=ms[0].best_iteration, 트리수_seed1=ms[1].best_iteration))
            print(f"{model} {h}분 {run} 트리 {ms[0].best_iteration}/{ms[1].best_iteration} {clock.time() - t0:.0f}s", flush=True)
        save("행별점수_LGBM.csv", pd.concat(rows))
        save("트리수.csv", pd.DataFrame(trees))

# 재현 점검: 4분 파생 C3 main은 앞 실험 저장 점수와 같아야 한다
old = pd.read_csv(FEAT / "행별점수.csv", encoding="utf-8-sig")
new = pd.concat(rows)
for n in ("검증", "시험"):
    a = old[old.모델.str.startswith("선택") & (old.구간 == n)].점수.to_numpy()
    b = new[(new.모델 == "LGBM_파생C3") & (new.라벨분 == 4) & (new.run == "main") & (new.구간 == n)].점수.to_numpy()
    print("재현 점검", n, "최대 점수차", np.abs(a - b).max())
check_input()
print(f"완료 {clock.time() - t0:.0f}s")
