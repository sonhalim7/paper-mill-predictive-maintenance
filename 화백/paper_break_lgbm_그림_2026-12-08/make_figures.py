"""제지 끊김 LightGBM 학습자료 그림 (PNG 300dpi). 입력은 읽기만 한다. 실행: python make_figures.py
출처 데이터: ProcessMiner, CC BY-NC-SA 4.0 (비상업)."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as mdates
from sklearn.metrics import precision_recall_curve, average_precision_score

OUT = Path(__file__).resolve().parent
RES = OUT.parents[1] / "코더" / "paper_break_lgbm_2026-12-08"
DATA = OUT.parents[1] / "분석관" / "paper_break_2026-12-08" / "data_2026-12-08_변경내역.csv"
read = lambda n: pd.read_csv(RES / n, encoding="utf-8-sig")
d = pd.read_csv(DATA, encoding="utf-8-sig", parse_dates=["time"])
M, T, IMP, S, CMP, STAT = map(read, ["지표.csv", "문턱지표.csv", "중요도_SHAP.csv", "행별점수.csv",
                                     "zscore_IQR_상위센서비교.csv", "zscore_IQR_센서별.csv"])
S["time"] = pd.to_datetime(S.time)

TEXT, SUB, GRAY, C1, C2, C3 = "#1F2933", "#52606D", "#848992", "#0072B2", "#D55E00", "#009E73"
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 13,
                     "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
                     "axes.titlesize": 14, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "legend.fontsize": 12})
SRC = "출처: ProcessMiner 제지공정(Ranjan 외, arXiv:1809.10717), CC BY-NC-SA 4.0(비상업) · 전체 기간 1999-05-01~05-29"
# (leaf, 실험, 파일 접두어, 표시)
VARIANTS = [(100, "B", "common", "A=B 동일 · 대표 설정(leaf 100)"),
            (10, "A", "A", "자료 A(x61 포함) · 추가 설정(leaf 10, 확증용 아님)"),
            (10, "B", "B", "자료 B(x61 제외) · 추가 설정(leaf 10, 확증용 아님)")]
made = []


def figure(title, h=5.8, **kw):
    fig, ax = plt.subplots(figsize=(10.5, h), layout="constrained", **kw)
    fig.suptitle(title, fontsize=16, fontweight="bold")
    return fig, ax


def save(fig, name, note):
    h = fig.get_figheight()
    bottom = ((note.count(chr(10)) + 2) * 0.24 + 0.2) / h  # 각주 줄 수만큼 아래를 비운다
    for legend in fig.legends:  # 범례는 각주 바로 위, 그 높이만큼 더 비운다
        legend.set_bbox_to_anchor((0.5, bottom - 0.1 / h), transform=fig.transFigure)
        bottom += 0.3 / h
    fig.get_layout_engine().set(rect=(0, bottom, 1, 1 - bottom))
    fig.text(0.5, 0.08 / h, f"{note}\n{SRC}", ha="center", va="bottom", fontsize=12, color=SUB, linespacing=1.4)
    fig.savefig(OUT / f"{name}.png", dpi=300, facecolor="white")
    plt.close(fig)
    made.append(name)


def pick(df, **kw):
    for k, v in kw.items():
        df = df[df[k] == v]
    return df


# 대표 설정에서 A=B 라는 라벨의 근거 확인
for task in ("원인", "예측"):
    a, b = pick(S, leaf=100, 과제=task, 실험="A"), pick(S, leaf=100, 과제=task, 실험="B")
    assert np.allclose(a.점수.values, b.점수.values)
ia, ib = (pick(IMP, leaf=100, 과제="원인", 실험=e).set_index("센서") for e in "AB")
for c in ("gain비중", "SHAP_평균절댓값_학습"):
    assert np.allclose(ia[c].drop("x61"), ib[c].loc[ia.index.drop("x61")]) and ia.loc["x61", c] == 0


def importance(leaf, exp, prefix, label):
    g = pick(IMP, leaf=leaf, 과제="원인", 실험=exp)
    fig, ax = figure(f"원인 분석: 모델이 많이 기댄 센서 상위 10\n{label}", 6.6, ncols=2)
    for a, col, scale, fmt, xlabel, color in [
            (ax[0], "gain비중", 100, "{:.1f}%", "gain 비중 (%)", C1),
            (ax[1], "SHAP_평균절댓값_학습", 1, "{:.3f}", "SHAP 평균 절댓값 (로그오즈)", C3)]:
        t = g.nlargest(10, col)
        v = t[col].values * scale
        bars = a.barh([f"{s} {n}" for s, n in zip(t.센서, t.설명)], v, color=color)
        a.bar_label(bars, labels=[fmt.format(x) for x in v], padding=3, fontsize=12)
        a.invert_yaxis()
        a.set_xlim(0, v.max() * 1.24)
        a.set_xlabel(xlabel)
        a.set_title("gain 순" if scale == 100 else "SHAP 순 (학습 구간)")
        a.tick_params(axis="y", labelsize=12)
    extra = ""
    if exp == "A":
        r = g[g.센서 == "x61"].iloc[0]
        extra = f" · x61: gain {r.gain비중:.1%}, SHAP {r.SHAP순위_학습}/61위"
    save(fig, f"{prefix}_importance_cause", f"학습 05-01~20, N=12,945행(끊김 84행) · seed 10개 평균{extra}\n중요도는 인과가 아니다")


def pr_curves(leaf, exp, prefix, label):
    tasks = ["원인", "예측"] if leaf == 100 else ["원인"]
    fig, axes = figure(f"시험 구간 PR 곡선과 우연 기준선\n{label}", 5.9, ncols=2)
    for a, task in zip(axes, tasks):
        s = pick(S, leaf=leaf, 과제=task, 실험=exp, 구간="시험")
        m = pick(M, leaf=leaf, 과제=task, 실험=exp, 구간="시험").iloc[0]
        p, r, _ = precision_recall_curve(s.라벨, s.점수)
        assert np.isclose(average_precision_score(s.라벨, s.점수), m.PR_AUC) and len(s) == m.행 and s.라벨.sum() == m.양성
        base = m.양성비율_PR기준선
        p[-1] = p[-2]  # sklearn이 덧붙인 (0,1) 점의 세로선을 없앤다
        a.step(r, p, where="pre", color=C1, lw=2, label="모델")
        a.axhline(base, color=C2, ls="--", lw=2, label=f"우연 {base:.3f}")
        t = pick(T, leaf=leaf, 과제=task, 실험=exp, 구간="시험", 규칙="검증F1최대").iloc[0]
        prec = 0 if np.isnan(t.precision) else t.precision
        a.plot(t.recall, prec, "o", ms=9, color=TEXT, clip_on=False, label="검증 F1 문턱")
        a.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="재현율 (recall, 0~1)", ylabel="정밀도 (precision, 0~1)")
        name = "원인(같은 시점)" if task == "원인" else "예측(직전 4분)"
        a.set_title(f"{name}: PR-AUC {m.PR_AUC:.3f}\n95% [{m.PR_하한:.3f}, {m.PR_상한:.3f}]\n"
                    f"N={m.행:,}행, 양성 {m.양성}행", fontsize=13)
        a.legend(loc="upper right")
    if leaf == 10:  # 두 번째 칸: 지표 막대
        a = axes[1]
        m = pick(M, leaf=leaf, 과제="원인", 실험=exp, 구간="시험").iloc[0]
        vals = [m.PR_AUC, m.ROC_AUC]
        err = [[m.PR_AUC - m.PR_하한, m.ROC_AUC - m.ROC_하한], [m.PR_상한 - m.PR_AUC, m.ROC_상한 - m.ROC_AUC]]
        a.bar(["PR-AUC", "ROC-AUC"], vals, yerr=err, color=[C1, C3], capsize=7, width=0.6)
        for i, (v, base) in enumerate(zip(vals, [m.양성비율_PR기준선, 0.5])):
            a.hlines(base, i - 0.38, i + 0.38, color=C2, ls="--", lw=2.5)
            a.text(i + 0.05, v + 0.015, f"{v:.3f}", ha="left", va="bottom")
        a.set(ylim=(0, 1.05), ylabel="점수 (0~1)")
        a.set_title("원인: 지표와 95% 구간\n점선 = 우연 기준\n(PR=양성 비율, ROC=0.5)", fontsize=13)
    save(fig, f"{prefix}_pr_curve", "시험 05-25~29 · 점수 = seed 10개 확률 평균 · 95% 구간 = 6시간 블록 부트스트랩")


def timeline(leaf, exp, prefix, label):
    fig, axes = figure(f"시험 구간: 시간에 따른 모델 점수와 실제 끊김\n{label}", 6.4, nrows=2, sharex=True, sharey=True)
    breaks = pick(S, leaf=leaf, 과제="원인", 실험=exp, 구간="시험").query("라벨 == 1").time
    assert len(breaks) == 22
    for a, task in zip(axes, ["원인", "예측"]):
        s = pick(S, leaf=leaf, 과제=task, 실험=exp, 구간="시험").set_index("time").점수
        full = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="2min"), method="nearest",
                         tolerance=pd.Timedelta("1min"))  # 기록 공백은 선을 잇지 않는다
        assert full.count() >= len(s) * 0.99
        t = pick(T, leaf=leaf, 과제=task, 실험=exp, 구간="시험", 규칙="검증F1최대").iloc[0]
        assert (s >= t.문턱).sum() == t.알람행
        for b in breaks:
            a.axvline(b, color=C2, lw=1.2, alpha=0.55, zorder=1)
        a.plot(breaks, np.full(len(breaks), 0.97), "v", color=C2, ms=8, transform=a.get_xaxis_transform(),
               label="실제 끊김 22행", clip_on=False)
        a.plot(full.index, full.values, color=C1, lw=1.2, label="모델 점수", zorder=3)
        a.axhline(t.문턱, color=TEXT, ls=":", lw=1.8, label="알람 문턱(검증 F1)")
        name = "원인(같은 시점)" if task == "원인" else "예측(직전 4분)"
        caught = f"감지 {t.감지끊김}/{t.평가가능끊김}건, 오경보 {t.오경보FP}행"
        a.set_title(f"{name}: N={len(s):,}행 · 문턱 {t.문턱:.3f} · {caught}", fontsize=13)
        a.set_ylabel("점수 (0~1)")
    top = pick(S, leaf=leaf, 실험=exp, 구간="시험").점수.max()
    axes[0].set_ylim(0, top * 1.15)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    axes[1].xaxis.set_major_locator(mdates.DayLocator())
    axes[1].set_xlabel("날짜 (1999년, 2분 간격)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=3)
    same = "" if leaf == 100 else " · 예측 칸은 A=B 동일"
    save(fig, f"{prefix}_timeline_test",
         "시험 05-25~29 · 끊김 22행(에피소드 16개, 가까운 표시는 겹침) · 두 칸의 세로축은 같음\n"
         f"점수는 보정된 확률이 아니다{same}")


for v in VARIANTS:
    importance(*v)
    pr_curves(*v)
    timeline(*v)

# --- 시간순 분할 ---
fig, ax = figure("데이터는 시간 순서대로 나눈다 (섞지 않음)\nA=B 동일", 5.0)
parts = [("학습", "1999-05-01", "1999-05-21", C1, (12945, 84)), ("검증", "1999-05-21", "1999-05-25", C3, (2699, 18)),
         ("시험", "1999-05-25", "1999-05-30", C2, (2754, 22))]
role = {"학습": "나무를 만든다", "검증": "멈춤 시점·문턱", "시험": "마지막 성능 확인"}
for name, lo, hi, color, expect in parts:
    lo, hi = pd.Timestamp(lo), pd.Timestamp(hi)
    m = (d.time >= lo) & (d.time < hi)
    n, k = int(m.sum()), int(d.y[m].sum())
    assert (n, k) == expect
    x0, x1 = mdates.date2num(lo), mdates.date2num(hi)
    ax.barh(1, x1 - x0, left=x0, height=0.9, color=color, alpha=0.18, edgecolor=color, lw=2)
    days = f"{lo:%m-%d}~{(hi - pd.Timedelta('1D')):%d}"
    ax.text((x0 + x1) / 2, 1, f"{name}\n{days}\n{n:,}행\n끊김 {k}", ha="center", va="center", fontsize=13)
    ax.text((x0 + x1) / 2, 1.58, role[name], ha="center", va="bottom", fontsize=12)
ax.plot(d.time[d.y == 1], np.full(124, 0.25), "|", ms=22, color=TEXT)
ax.text(mdates.date2num(pd.Timestamp("1999-05-01")), 0.0, "세로 눈금 = 실제 끊김 124행(겹쳐 보임)", fontsize=12)
ax.set(ylim=(-0.15, 1.85), yticks=[], xlabel="날짜 (1999년) · 과거 → 미래")
ax.spines["left"].set_visible(False)
ax.xaxis_date()
ax.set_xlim(pd.Timestamp("1999-05-01"), pd.Timestamp("1999-05-30"))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
ax.xaxis.set_major_locator(mdates.DayLocator([1, 5, 9, 13, 17, 21, 25, 29]))
save(fig, "common_split_time", "N=18,398행(끊김 124행) · 행·끊김 수는 원인 과제 기준(예측 과제는 끊김 행을 뺌)")

# --- x61 누출 ---
one, zero = d[d.x61 == 1], d[d.x61 == 0]
assert (len(one), int(one.y.sum()), len(zero), int(zero.y.sum())) == (19, 19, 18379, 105)
fig, ax = figure("x61 누출: x61=1 인 19행은 전부 끊김 행\nA=B 공통 설명 (A는 x61 포함, B는 제외)", 5.6,
                 ncols=2, width_ratios=[1.1, 1])
rate = [100, 105 / 18379 * 100]
bars = ax[0].bar(["x61 = 1", "x61 = 0"], rate, color=[C2, GRAY], width=0.6)
ax[0].bar_label(bars, labels=["100%\n(19/19행)", f"{rate[1]:.2f}%\n(105/18,379행)"], padding=3)
ax[0].set(ylim=(0, 122), yticks=range(0, 101, 20), ylabel="그 중 끊김 행의 비율 (%)")
ax[0].set_title("값만 봐도 정답이 새어 나온다")
split = read("x61_구간별.csv")
assert split["x61=1"].tolist() == split["x61=1이면서 끊김"].tolist() == [13, 4, 2]
bars = ax[1].bar(split.구간, split["x61=1"], color=C2, width=0.6)
ax[1].bar_label(bars, labels=[f"{a}행 (끊김 {a})" for a in split["x61=1"]], padding=3)
ax[1].set(ylim=(0, 16), ylabel="x61=1 행 수 (행)")
ax[1].set_title("구간별 x61=1 행 수")
save(fig, "common_x61_leak", "N=18,398행 · 예측 과제는 끊김 행을 빼므로 x61이 전부 0이 된다")

# --- z-score / IQR 개념 (실제 센서 x2) ---
x = d.x2
st = STAT[STAT.센서 == "x2"].iloc[0]
mean, std, q1, q3, iqr = x.mean(), x.std(), x.quantile(.25), x.quantile(.75), x.quantile(.75) - x.quantile(.25)
bins = np.histogram_bin_edges(x, bins=80)
for name, title, lo, hi, marks, expect, formula in [
        ("common_concept_zscore", "z-score: 평균에서 표준편차 몇 개만큼 떨어졌나", mean - 3 * std, mean + 3 * std,
         [(mean, f"평균 {mean:.2f}", "-"), (mean - 3 * std, f"z=-3\n{mean - 3 * std:.2f}", "--"),
          (mean + 3 * std, f"z=+3\n{mean + 3 * std:.2f}", "--")], int(st.z3_확인후보행),
         f"z = (값 - 평균) / 표준편차 · 평균 {mean:.2f}, 표준편차 {std:.2f} · |z|>3 이면 확인 후보"),
        ("common_concept_iqr", "IQR: 가운데 50%의 폭으로 경계를 정한다", q1 - 1.5 * iqr, q3 + 1.5 * iqr,
         [(q1, f"Q1\n{q1:.2f}", "-"), (q3, f"Q3\n{q3:.2f}", "-"),
          (q1 - 1.5 * iqr, f"하한\n{q1 - 1.5 * iqr:.2f}", "--"), (q3 + 1.5 * iqr, f"상한\n{q3 + 1.5 * iqr:.2f}", "--")],
         int(st.IQR_확인후보행),
         f"IQR = Q3 - Q1 = {iqr:.2f} · 하한 = Q1 - 1.5×IQR, 상한 = Q3 + 1.5×IQR · 밖이면 확인 후보")]:
    out = int(((x < lo) | (x > hi)).sum())
    assert out == expect
    fig, ax = figure(f"{title}\nA=B 동일 · 예: 센서 x2 (CT#1 BLADE PSI)", 5.8)
    counts, _, patches = ax.hist(x, bins=bins, color=GRAY)
    assert counts.sum() == len(x)
    for p in patches:
        if p.get_x() + p.get_width() <= lo or p.get_x() >= hi:
            p.set_color(C2)
    if "iqr" in name:
        ax.axvspan(q1, q3, color=C1, alpha=0.15)
    ax.set_ylim(0, counts.max() * 1.35)
    for v, text, ls in marks:
        ax.axvline(v, color=TEXT if ls == "--" else C1, ls=ls, lw=1.8, ymax=0.8)
        ax.text(v, counts.max() * 1.10, text, ha="center", va="bottom", fontsize=12)
    ax.set(xlabel="x2 값 (중심화된 값, 실제 단위 미상)", ylabel="행 수 (행)")
    save(fig, name, f"{formula}\nN=18,398행 중 경계 밖 {out:,}행({out / len(x):.1%}) · 확인 후보이며 불량이 아니다 · 막대 80구간")

# --- 상위 센서: 평상시 vs 직전 (vs 끊김 행) ---
top = pick(IMP, leaf=100, 과제="원인", 실험="B").nsmallest(10, "SHAP순위_학습")
groups = [("평상시", 13772, GRAY, "o", ""), ("직전4분", 239, C1, "s", "///"), ("끊김행", 124, C2, "^", "xx")]
labels = [f"{s} {n}" for s, n in zip(top.센서, top.설명)]
y = np.arange(10)
data = {g: pick(CMP, 구간=g).set_index("센서").loc[top.센서] for g, *_ in groups}
for g, n, *_ in groups:
    assert (data[g].n == n).all()
legend = [f"{g.replace('직전4분', '직전 4분')} (n={n:,})" for g, n, *_ in groups]

fig, ax = figure("원인 상위 10 센서: 평상시·직전·끊김 행의 z-score\nA=B 동일", 6.8)
for i, (g, n, color, marker, _) in enumerate(groups):
    t, pos = data[g], y + (i - 1) * 0.25
    ax.hlines(pos, t.z_Q1, t.z_Q3, color=color, lw=3.5)
    ax.plot(t.z_중앙값, pos, marker, color=color, ms=8, mec=TEXT, label=legend[i])
ax.axvline(0, color=TEXT, lw=1)
for k in range(9):
    ax.axhline(k + 0.5, color="#DDE0E4", lw=0.8)
lim = np.ceil(max(abs(data[g][["z_Q1", "z_Q3"]].values).max() for g, *_ in groups) * 2) / 2
ax.set(yticks=y, yticklabels=labels, xlim=(-lim, lim), ylim=(9.6, -0.6), xlabel="z-score (표준편차 단위, 0 = 전체 평균)")
fig.legend(loc="lower center", ncols=3)
save(fig, "common_compare_zscore",
     "표식 = 중앙값, 가로선 = Q1~Q3 · 평균·표준편차는 전체 18,398행 기준\n평상시 = 끊김 앞뒤 60분 제외 · 직전 = 끊김 전 4분 · 검정하지 않음")

fig, ax = figure("원인 상위 10 센서: 경계 밖(확인 후보) 행의 비율\nA=B 동일", 7.0, ncols=2, sharey=True, sharex=True)
for a, col, title in zip(ax, ["z3_비율", "IQR밖_비율"], ["z-score 기준 (|z|>3)", "IQR 기준 (1.5×IQR 밖)"]):
    for i, (g, n, color, _, hatch) in enumerate(groups):
        v = data[g][col].values * 100
        bars = a.barh(y + (i - 1) * 0.28, v, 0.28, color=color, hatch=hatch, edgecolor="white", label=legend[i])
        a.bar_label(bars, fmt="%.1f", padding=2, fontsize=12)
    a.set_title(title)
    a.set_xlabel("각 구간 행 중 비율 (%)")
ax[0].set(yticks=y, yticklabels=labels, ylim=(9.5, -0.5), xlim=(0, max(data[g].IQR밖_비율.max() for g, *_ in groups) * 118))
ax[0].tick_params(axis="y", labelsize=12)
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncols=3)
save(fig, "common_compare_outside",
     "숫자 = % · 분모는 범례의 n(행) · 경계는 전체 18,398행 기준 · 확인 후보이며 불량이 아니다")

print(len(made), *made, sep="\n")
