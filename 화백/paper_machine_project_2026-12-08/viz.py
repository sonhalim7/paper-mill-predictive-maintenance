# === [공통] 데이터 읽기와 설정 (원본은 읽기만) ===
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
DATA = OUT.parents[1] / "분석관" / "paper_break_2026-12-08" / "data_2026-12-08_변경내역.csv"
d = pd.read_csv(DATA, encoding="utf-8-sig", parse_dates=["time"])
brk = d.y == 1

# 직전: 앞 60분에 다른 끊김이 없는 '첫 끊김'의 30분 전 ~ 직전 행 / 평상시: 모든 끊김의 앞뒤 60분 제외
times = d.time[brk]
first = times[~(times.diff() <= pd.Timedelta("60min"))]
pre = pd.Series(False, index=d.index)
normal = pre.copy() | True
for t in first:
    pre |= (d.time >= t - pd.Timedelta("30min")) & (d.time < t)
for t in times:
    normal &= (d.time - t).abs() > pd.Timedelta("60min")
assert (len(d), brk.sum(), len(first), pre.sum(), normal.sum()) == (18398, 124, 96, 1369, 13772)

BLUE, RED, GREY = "#0072B2", "#D55E00", "#848992"
SENSORS = {"x2": "CT#1 BLADE PSI", "x3": "CT#2 BLADE PSI", "x10": "RS BW SPREAD MD", "x38": "C1MoSprdMD"}
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 13,
                     "axes.titlesize": 14, "figure.titlesize": 17, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300})
SOURCE = ("기간 1999-05-01 ~ 05-29 | 출처: ProcessMiner (Ranjan 외, arXiv:1809.10717) | "
          "CC BY-NC-SA 4.0 (비상업)")


def save(fig, name, note):
    fig.supxlabel(f"{note}\n{SOURCE}", fontsize=12, color="#52606D")
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


# === [G1] 클래스 불균형 ===
counts = d.y.value_counts().sort_index()
share = counts / len(d) * 100
fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
bars = ax.bar(["정상 기록 (y=0)", "끊김 기록 (y=1)"], counts, color=[BLUE, RED], width=0.55)
ax.bar_label(bars, labels=[f"{n:,}행 ({p:.2f}%)" for n, p in zip(counts, share)], padding=4)
ax.set_ylabel("행 수 (1행 = 2분 기록)")
ax.set_ylim(0, counts.max() * 1.12)
ax.yaxis.set_major_formatter("{x:,.0f}")
fig.suptitle("끊김 기록은 약 150행 중 1행꼴")
save(fig, "G1_class_imbalance", f"N = {len(d):,}행")
print("[G1] 클래스별 행 수:", counts.to_dict())
print(f"[G1] 끊김 비율: {share[1]:.2f}% (정상 {counts[0] / counts[1]:.0f}행당 끊김 1행)")


# === [G2] 일별 끊김 수와 기록 공백 ===
grid = pd.date_range(d.time.min(), d.time.max(), freq="2min")
missing = pd.Series(~grid.isin(d.time), index=grid)
gap_h = missing.resample("D").sum() * 2 / 60
daily = d.set_index("time").y.resample("D").sum()
assert missing.sum() == 1766 and daily.sum() == 124
fig, (a, b) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout="constrained")
x = daily.index.day
a.bar_label(a.bar(x, daily, color=RED), fontsize=12)
a.set_ylabel("끊김 (건/일)")
a.set_ylim(0, daily.max() * 1.18)
b.bar(x, gap_h, color=GREY)
b.set_ylabel("기록 공백 (시간/일)")
b.set_xlabel("1999년 5월 (일)")
b.set_xticks(x, x, fontsize=12)
fig.suptitle("일별 끊김 수와 기록이 빈 시간")
save(fig, "G2_daily_breaks_gaps",
     "끊김 N = 124건 | 공백 = 2분 간격에서 빠진 칸(원인은 데이터에 없음) | 29일은 00:06까지만 기록")
print("[G2] 일별 끊김: 중앙값", daily.median(), "/ Q1", daily.quantile(.25), "/ Q3", daily.quantile(.75))
print("[G2] 끊김 많은 날:", {t.day: int(v) for t, v in daily.nlargest(4).items()})
print(f"[G2] 빈 칸 {missing.sum():,} / 전체 {len(grid):,}칸 = {gap_h.sum():.1f}시간")
print("[G2] 공백 긴 날(시간):", {t.day: round(v, 1) for t, v in gap_h.nlargest(3).items()})


# === [G3] 지종(x28)별, 시각대별 끊김 비율 ===
def rate_table(key):
    t = d.groupby(key).y.agg(["sum", "count"])
    n, p, z = t["count"], t["sum"] / t["count"], 1.96
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return t.assign(per1000=p * 1000, low=(center - half) * 1000, high=(center + half) * 1000)


grade, hour = rate_table(d.x28.astype(int)), rate_table(d.time.dt.hour // 2 * 2)
fig, (a, b) = plt.subplots(2, 1, figsize=(10, 8), layout="constrained")
colors = [BLUE if k > 2 else "#C9CCD1" for k in grade["sum"]]
bars = a.bar(grade.index.astype(str), grade.per1000, color=colors)
g = grade.rename(columns={"sum": "k", "count": "n"})
a.bar_label(bars, fontsize=12, labels=[f"{r.per1000:.1f}\n({r.k}/{r.n:,})" for r in g.itertuples()])
a.set_title("지종(x28)별. 막대 위: 비율 (끊김/행). 옅은 막대는 끊김 2건 이하")
a.set_ylim(0, grade.per1000.max() * 1.3)
bars = b.bar([f"{h:02d}~{h + 2:02d}" for h in hour.index], hour.per1000, color=BLUE)
b.bar_label(bars, labels=[f"{int(k)}건" for k in hour["sum"]], fontsize=12)
b.set_title("시각대(2시간)별. 막대 위: 끊김 건수")
b.set_ylim(0, hour.per1000.max() * 1.18)
b.tick_params(axis="x", labelsize=12)
for ax in (a, b):
    ax.set_ylabel("끊김 (건/1,000행)")
fig.suptitle("지종과 시각대에 따른 끊김 비율")
save(fig, "G3_grade_hour_rate", f"N = {len(d):,}행, 끊김 124건 | 분모는 각 막대에 해당하는 행 수")
print("[G3] 지종별 (sum=끊김, count=행, low~high=Wilson 95%, 행이 독립이라는 가정)")
print(grade.round(1).to_string())
print("[G3] 시각대별")
print(hour.round(1).to_string())


# === [G4] 끊김 직전 30분 vs 평상시 분포 (박스플롯) ===
fig, axes = plt.subplots(1, 4, figsize=(10, 5.8), layout="constrained")
for ax, (s, name) in zip(axes, SENSORS.items()):
    groups = [d.loc[normal, s], d.loc[pre, s]]
    box = ax.boxplot(groups, showfliers=False, patch_artist=True, widths=0.6,
                     medianprops={"color": "black", "linewidth": 2})
    for patch, color in zip(box["boxes"], ["#BFC3C9", "#F2B183"]):
        patch.set_facecolor(color)
    ax.set_xticks([1, 2], ["평상시", "직전\n30분"])
    ax.set_title(f"{s}\n{name}", fontsize=12)
    for label, v in zip(["평상시", "직전"], groups):
        q1, med, q3 = v.quantile([.25, .5, .75])
        out = ((v < q1 - 1.5 * (q3 - q1)) | (v > q3 + 1.5 * (q3 - q1))).sum()
        print(f"[G4] {s:3s} {label}: n={len(v):,} 중앙값={med:.4f} Q1={q1:.4f} Q3={q3:.4f} "
              f"std={v.std():.4f} 그림에서 숨긴 점={out}")
axes[0].set_ylabel("센서값 (중심화 값, 단위 미공개)")
fig.suptitle("끊김 직전 30분과 평상시의 센서값 분포")
save(fig, "G4_box_pre_vs_normal",
     f"평상시 {normal.sum():,}행, 직전 {pre.sum():,}행(첫 끊김 92건) | 1.5·IQR 밖 점은 생략\n"
     "패널마다 세로축 범위가 다름")


# === [G5] 끊김 전 60분 흐름 (첫 끊김 96건) ===
offsets = np.arange(-60, 1, 2)
by_time = d.set_index("time")
fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), sharex=True, layout="constrained")
for ax, (s, name) in zip(axes.flat, SENSORS.items()):
    # 행 번호가 아니라 시각으로 맞춘다. 기록이 없는 시각은 NaN
    m = pd.DataFrame([by_time[s].reindex(t + pd.to_timedelta(offsets, "min")).to_numpy() for t in first],
                     columns=offsets)
    ax.fill_between(offsets, m.quantile(.25), m.quantile(.75), color=BLUE, alpha=0.2, label="가운데 50%")
    ax.plot(offsets, m.median(), color=BLUE, marker="o", ms=4, label="중앙값")
    ax.plot(0, m[0].median(), "s", color=RED, ms=10, label="끊김 시각")
    ax.axhline(d.loc[normal, s].median(), color="#333333", ls="--", label="평상시 중앙값")
    ax.set_title(f"{s} ({name})")
    n = m.count()
    print(f"[G5] {s:3s} 중앙값 -60분={m[-60].median():.4f} -30분={m[-30].median():.4f} "
          f"-2분={m[-2].median():.4f} 0분={m[0].median():.4f} | 시점별 n={n.min()}~{n.max()}")
for ax in axes[1]:
    ax.set_xlabel("끊김까지 남은 시간 (분)")
for ax in axes[:, 0]:
    ax.set_ylabel("센서값 (중심화)")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=4, fontsize=12,
           title="끊김 전 60분 동안의 센서 흐름", title_fontsize=17, frameon=False)
save(fig, "G5_before_break_60min", "첫 끊김 96건, 시점별 n은 기록이 있는 건만 | 패널마다 세로축 범위가 다름")


# === [G6] 센서 산점도: 평상시와 직전 30분 ===
fig, axes = plt.subplots(1, 2, figsize=(10, 6), layout="constrained")
for ax, (sx, sy) in zip(axes, [("x2", "x3"), ("x38", "x10")]):
    ax.scatter(d.loc[normal, sx], d.loc[normal, sy], s=6, color=GREY, alpha=0.25, label="평상시")
    ax.scatter(d.loc[pre, sx], d.loc[pre, sy], s=14, color=RED, marker="^", alpha=0.5, label="직전 30분")
    ax.set_xlabel(f"{sx} ({SENSORS[sx]})")
    ax.set_ylabel(f"{sy} ({SENSORS[sy]})")
    r = d.loc[normal | pre, [sx, sy]].corr(method="spearman").iloc[0, 1]
    ax.set_title(f"{sx} × {sy}  (순위상관 {r:.2f})")
    print(f"[G6] {sx}-{sy} Spearman={r:.3f}")
# x38·x10은 오른쪽 꼬리가 길어 가운데를 확대하고, 범위 밖 점 수를 적는다
XMAX, YMAX = 1.0, 0.6
outside = ((d.x38 > XMAX) | (d.x10 > YMAX)) & (normal | pre)
axes[1].set_xlim(-0.2, XMAX)
axes[1].set_ylim(-0.12, YMAX)
axes[1].set_title(axes[1].get_title() + "\n확대 표시", fontsize=13)
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2, markerscale=2,
           title="두 센서를 함께 본 분포", title_fontsize=17, frameon=False)
save(fig, "G6_scatter",
     f"평상시 {normal.sum():,}행, 직전 {pre.sum():,}행 | 단위: 중심화 값\n"
     f"오른쪽 그림 범위 밖: 평상시 {(outside & normal).sum()}점, 직전 {(outside & pre).sum()}점")
print(f"[G6] 확대 범위 밖: 평상시 {(outside & normal).sum()}, 직전 {(outside & pre).sum()}")


# === [G7] z-score·IQR 이상 '확인 후보' (불량 판정 아님) ===
fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True, layout="constrained")
for ax, (s, name) in zip(axes, SENSORS.items()):
    v = d[s]
    q1, q3 = v.quantile([.25, .75])
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    z_out = (v - v.mean()).abs() > 3 * v.std()
    iqr_out = (v < lo) | (v > hi)
    ax.plot(d.time, v, ".", ms=2, color=GREY)
    ax.plot(d.time[z_out], v[z_out], ".", ms=4, color=RED)
    for y, ls, c in [(lo, "--", BLUE), (hi, "--", BLUE),
                     (v.mean() - 3 * v.std(), ":", "black"), (v.mean() + 3 * v.std(), ":", "black")]:
        ax.axhline(y, ls=ls, color=c, lw=1.3)
    ax.set_title(f"{s} ({name}): |z|>3 {z_out.sum():,}행, IQR 밖 {iqr_out.sum():,}행", fontsize=13)
    ax.set_ylabel("중심화 값")
    print(f"[G7] {s:3s} |z|>3={z_out.sum()} IQR밖={iqr_out.sum()} (하한 {lo:.4f}, 상한 {hi:.4f}) | "
          f"|z|>3 비율: 평상시 {z_out[normal].mean():.2%}, 직전 {z_out[pre].mean():.2%} | "
          f"IQR밖 비율: 평상시 {iqr_out[normal].mean():.2%}, 직전 {iqr_out[pre].mean():.2%}")
axes[-1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m-%d"))
fig.suptitle("z-score와 IQR로 고른 확인 후보")
save(fig, "G7_zscore_iqr",
     f"N = {len(d):,}행 | 파란 파선: 1.5·IQR 경계, 검은 점선: 평균±3std, 주황 점: |z|>3\n"
     "후보는 불량이 아니라 확인 대상")


# === [G8] 그대로 쓰면 안 되는 데이터 2종 ===
fig = plt.figure(figsize=(10, 8), layout="constrained")
gs = fig.add_gridspec(2, 3)
a = fig.add_subplot(gs[0, :])
t = d.groupby(d.x61.astype(int)).y.agg(["sum", "count"])
bars = a.barh([f"x61 = {i}" for i in t.index], t["sum"] / t["count"] * 100, color=[BLUE, RED])
a.bar_label(bars, labels=[f"{k:,}/{n:,} = {k / n:.2%}" for k, n in t.values], padding=4)
a.set_xlim(0, 130)
a.set_xticks(range(0, 101, 20))
a.set_xlabel("그 행이 끊김(y=1)인 비율 (%)")
a.set_title("① x61(EventPress)=1인 행은 전부 끊김 행")
print("[G8] x61별 (끊김, 행):", {i: (int(k), int(n)) for i, (k, n) in zip(t.index, t.values)})
for i, s in enumerate(["x25", "x32", "x51"]):
    ax = fig.add_subplot(gs[1, i])
    fixed = d[s] == d[s].min()
    std = [d[s].std(), d.loc[~fixed, s].std()]
    ax.bar_label(ax.bar(["포함", "제외"], std, color=[RED, BLUE]), fmt="%.2f", padding=3)
    ax.set_ylim(0, std[0] * 1.15)
    ax.set_title(f"② {s}: {d[s].min():,.2f}\n고정 {fixed.sum()}행", fontsize=13)
    ax.set_ylabel("표준편차 (중심화 값)" if i == 0 else "")
    print(f"[G8] {s}: 고정값 {d[s].min()} {fixed.sum()}행(끊김 {brk[fixed].sum()}) | "
          f"std 포함 {std[0]:.3f} -> 제외 {std[1]:.3f} ({std[0] / std[1]:.1f}배) | "
          f"평균 {d[s].mean():.3f} -> {d.loc[~fixed, s].mean():.3f}")
fig.suptitle("누출 신호와 고정 극단값")
save(fig, "G8_bad_data",
     f"N = {len(d):,}행 | ② 포함/제외 = 고정 극단값 행을 넣고/빼고 계산 (패널마다 축 다름)")

# === [검증] 기존 z/IQR 집계와 대조 (문서에는 싣지 않아도 됨) ===
ref = pd.read_csv(OUT.parents[1] / "코더" / "paper_break_lgbm_2026-12-08" / "zscore_IQR_센서별.csv",
                  encoding="utf-8-sig", index_col="센서")
for s in SENSORS:
    v, r = d[s], ref.loc[s]
    assert ((v - v.mean()).abs() > 3 * v.std()).sum() == r["z3_확인후보행"]
    assert ((v < r["IQR하한"]) | (v > r["IQR상한"])).sum() == r["IQR_확인후보행"]
print("[검증] G7 후보 행 수가 기존 zscore_IQR_센서별.csv와 일치")
