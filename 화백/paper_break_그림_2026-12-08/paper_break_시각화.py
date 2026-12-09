# 주의: 그림에는 시험 구간(05-25~29)이 들어 있다. 이 그림을 보고 LightGBM 변수를 고르지 말 것.
# %% 0. 준비: 데이터 읽기 (읽기만 한다)
from pathlib import Path
from itertools import combinations
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA = HERE.parents[1] / "분석관" / "paper_break_2026-12-08"

df = pd.read_csv(DATA / "data_2026-12-08_변경내역.csv", parse_dates=["time"])
tags = pd.read_csv(DATA / "태그설명.csv")
NAME = dict(zip(tags["열이름"], tags["tag-description(원문)"]))

plt.rcParams.update({
    "font.family": "Malgun Gothic", "axes.unicode_minus": False,
    "font.size": 13, "axes.titlesize": 15, "axes.titleweight": "bold",
    "text.color": "#1F2933", "axes.labelcolor": "#1F2933",
})
BLUE, ORANGE, GRAY = "#0072B2", "#D55E00", "#848992"
SRC = ("기간 1999-05-01 00:00 ~ 05-29 00:06 | 출처: ProcessMiner, Ranjan 외 arXiv:1809.10717 "
       "(figshare 재게시본), CC BY-NC-SA 4.0 비상업")
AXIS = "축 범위는 센서별 0.5~99.5%(박스 수염 끝 포함)."
UNIT = "센서값은 중심화된 값(실제 단위 아님). 태그 설명은 파일의 tag-map 원문(공식 여부 미확인)."

NO_SELECT = "주의: 이 그림(시험 구간 05-25~29 포함)을 보고 LightGBM 변수를 고르지 말 것."


def label(s):
    return f"{s}  {NAME[s]}"


def save(fig, filename, note):
    # 제목 아래, 그래프 아래에 각주를 붙이고 300 DPI로 저장
    fig.text(0.01, -0.03, note + "\n" + NO_SELECT + "\n" + SRC, ha="left", va="top", fontsize=12, color="#52606D")
    fig.savefig(HERE / filename, dpi=300, bbox_inches="tight", facecolor="white")
    plt.show()
    plt.close(fig)


# %% 1. 구간 나누기: 끊김 직전 30분 / 평상시
breaks = df.loc[df.y == 1, "time"].reset_index(drop=True)
first = breaks[~(breaks.diff() <= pd.Timedelta("60min"))]   # 앞 60분에 다른 끊김이 없는 끊김


def window(t, minutes):
    # 끊김 시각 t의 직전 구간 (끊김 행 자체와 다른 끊김 행은 제외)
    return (df.time >= t - pd.Timedelta(minutes=minutes)) & (df.time < t) & (df.y == 0)


pre = np.logical_or.reduce([window(t, 30) for t in first])
near = np.logical_or.reduce([(df.time - t).abs() <= pd.Timedelta("60min") for t in breaks])
normal = ~near   # 모든 끊김의 앞뒤 60분을 뺀 행
N_PRE, N_NORMAL = int(pre.sum()), int(normal.sum())

# 분석.md 수치와 같은지 확인
assert (len(df), len(breaks), len(first), N_PRE, N_NORMAL) == (18398, 124, 96, 1369, 13772)
N_PRE_BREAKS = sum(window(t, 30).any() for t in first)   # 직전 30분에 기록이 있는 끊김
assert N_PRE_BREAKS == 92
GROUP_NOTE = (f"직전 = 앞 60분에 다른 끊김이 없는 끊김 {len(first)}건 중 직전 행이 있는 {N_PRE_BREAKS}건의 "
              f"직전 30분 {N_PRE:,}행(끊김 행 제외) | "
              f"평상시 = 모든 끊김 앞뒤 60분 제외 {N_NORMAL:,}행")

# 점 그림용: 평상시에서 직전과 같은 수만 무작위로 뽑는다 (박스·중앙값은 전체 행으로 계산)
sample = df[normal].sample(N_PRE, random_state=0)

# %% (a) 날짜순 끊김 발생 시점과 데이터 공백
grid = pd.date_range(df.time.min(), df.time.max(), freq="2min")
days = pd.date_range("1999-05-01", "1999-05-29")
full = pd.date_range(days[0], periods=len(days) * 720, freq="2min")
# 0=기록 있음, 1=공백, 2=조사 기간 밖
state = np.where(full.isin(df.time), 0, np.where(full <= grid[-1], 1, 2)).reshape(len(days), 720).T
assert (state == 1).sum() == 1766

daily = df.groupby(df.time.dt.normalize()).y.agg(["sum", "size"])
assert daily["sum"].sum() == 124 and len(daily) == 29
x = np.arange(len(days))

fig, (a1, a2) = plt.subplots(2, 1, figsize=(16, 10), sharex=True,
                             height_ratios=[1, 2], layout="constrained")
a1.bar(x, daily["sum"], color=BLUE)
for i, v in enumerate(daily["sum"]):
    a1.text(i, v + 0.2, str(v), ha="center", fontsize=12)
a1.set(ylabel="끊김 수 (건/일)", ylim=(0, daily["sum"].max() + 2),
       title="일별 끊김 수 (총 124건, 05-29는 4행만 있음)")

from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.cbook import boxplot_stats
a2.imshow(state, aspect="auto", cmap=ListedColormap(["#EAF2F8", "#555B66", "white"]),
          vmin=0, vmax=2, extent=(-0.5, len(days) - 0.5, 24, 0), interpolation="none")
bx = (breaks.dt.normalize() - days[0]).dt.days
by = breaks.dt.hour + breaks.dt.minute / 60
a2.scatter(bx, by, marker="x", s=60, lw=2, color=ORANGE)
a2.set(ylabel="시각 (시)", xlabel="1999년 5월 (일)", yticks=range(0, 25, 3),
       title="끊김 시점과 데이터 공백 (2분 칸 1,766개 비어 있음)")
a2.set_xticks(x, [d.day for d in days])
a2.legend(handles=[Line2D([], [], marker="x", ls="", color=ORANGE, mew=2, label="끊김 (124건)"),
                   Patch(color="#555B66", label="데이터 공백"),
                   Patch(color="#EAF2F8", label="기록 있음"),
                   Patch(fc="white", ec=GRAY, label="조사 기간 밖")],
          loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
save(fig, "2026-12-08_a_일별끊김_공백_v01.png", f"N = {len(df):,}행(2분 간격), 끊김 124행")


# %% (b) 시각대·지종별 끊김 비율 (분모 = 해당 구간의 운전 행 수)
def wilson(k, n, z=1.96):
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (mid - half) * 1000, (mid + half) * 1000


fig, axes = plt.subplots(2, 1, figsize=(17, 11), layout="constrained")
overall = df.y.mean() * 1000
# 18시가 가장 높아 보이지만 24개를 한꺼번에 본 것 -> 이항검정(양측) p와 24배 보정값
h18 = df[df.time.dt.hour == 18].y
prob = [math.comb(len(h18), i) * df.y.mean() ** i * (1 - df.y.mean()) ** (len(h18) - i) for i in range(len(h18) + 1)]
p18 = sum(q for q in prob if q <= prob[h18.sum()] * (1 + 1e-7))
for ax, key, title, xlabel, top in [
        (axes[0], df.time.dt.hour, "시각대별 끊김 비율", "시각 (시)", 22),
        (axes[1], df.x28.astype(int), "지종(x28 Grade&Bwt)별 끊김 비율", "지종 번호", 50)]:
    g = df.groupby(key).y.agg(["sum", "size"])
    assert g["sum"].sum() == 124 and g["size"].sum() == len(df)
    rate = g["sum"] / g["size"] * 1000
    lo, hi = wilson(g["sum"], g["size"])
    pos = np.arange(len(g))
    few = g["sum"] <= 2
    ax.bar(pos, rate, color=np.where(few, "#C5C9D0", BLUE), hatch=None)
    ax.errorbar(pos, rate, yerr=[rate - lo, np.minimum(hi, top) - rate],
                fmt="none", ecolor="#333333", capsize=3)
    for i in pos:
        if hi.iloc[i] > top:   # 구간 상단이 축 밖이면 숫자로 알림
            ax.text(i + 0.12, top * 0.93, f"구간 상단 {hi.iloc[i]:.0f}", fontsize=12)
    ax.axhline(overall, color=ORANGE, ls="--", label=f"전체 평균 {overall:.1f}")
    ax.set_xticks(pos, [f"{i}\n{k}건\n/{n:,}" for i, k, n in zip(g.index, g["sum"], g["size"])], fontsize=12)
    ax.set(title=title, ylabel="끊김 / 운전 행 1,000개", ylim=(0, top),
           xlabel=xlabel + "  (눈금 아래: 끊김 건수 / 운전 행 수)")
    ax.legend(loc="upper right", frameon=False)
save(fig, "2026-12-08_b_시각대_지종_비율_v01.png",
     f"N = {len(df):,}행, 끊김 124건. 검은 선 = Wilson 95% 구간(끊김이 서로 독립이라고 가정한 근사). "
     "연회색 막대 = 끊김 2건 이하.\n운전 행 = 데이터에 기록된 행. 지종은 돌린 시기가 서로 다름.\n"
     f"다중 비교 주의: 18시는 단독으로 p={p18:.3f}이지만 24개 시각 보정(Bonferroni) 시 약 {p18 * 24:.2f}. "
     "여러 막대 중 높은 것만 골라 읽지 말 것(지종도 같음).")


# %% (c)(d)(e) 센서를 받아서 그리는 함수
def limits(s):
    # 극단값 때문에 점이 뭉개지지 않게 0.5~99.5% 범위를 보되, 박스 수염 끝은 항상 안에 넣는다
    v = df.loc[pre | normal, s]
    lo, hi = v.quantile([0.005, 0.995])
    for m in (pre, normal):
        box = boxplot_stats(df.loc[m, s])[0]
        lo, hi = min(lo, box["whislo"]), max(hi, box["whishi"])
    pad = (hi - lo) * 0.05 or 1
    return lo - pad, hi + pad


def outside_pre(sensors):
    # 직전 행 중 축 밖인 행
    ok = np.logical_and.reduce([df[s].between(*limits(s)) for s in sensors])
    return pre_breaks(~ok)


def pre_breaks(mask):
    # mask에 해당하는 직전 행 수와, 그 행들이 속한 끊김
    rows = df.time[pre & mask]
    hit = sorted({first[first > t].iloc[0] for t in rows})
    text = f"직전 {len(rows)}행(끊김 {len(hit)}건)"
    if 0 < len(hit) <= 4:   # 몇 건에 몰려 있으면 날짜를 밝힌다
        text += "\n" + ", ".join(sorted({t.strftime("%m-%d") for t in hit})) + " 끊김에서만"
    return text


def plot_dist(sensors, filename):
    # (c) 직전 vs 평상시 점 분포(점 수 같게) + 박스(전체 행의 중앙값, 사분위)
    fig, axes = plt.subplots(1, len(sensors), figsize=(4.5 * len(sensors), 7.5),
                             layout="constrained", squeeze=False)
    rng = np.random.default_rng(0)
    for ax, s in zip(axes[0], sensors):
        for i, (points, mask, color) in enumerate([(sample, normal, GRAY), (df[pre], pre, ORANGE)]):
            ax.scatter(i + rng.uniform(-0.32, 0.32, len(points)), points[s], s=8, color=color,
                       alpha=0.35, lw=0, rasterized=True)
            v = df.loc[mask, s]
            ax.boxplot(v, positions=[i], widths=0.3, showfliers=False,
                       medianprops={"color": "black", "lw": 2.5})
            q1, med, q3 = v.quantile([0.25, 0.5, 0.75])
            ax.text(i, -0.15, f"중앙값 {med:.3g}\nIQR {q3 - q1:.3g}",
                    transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=12)
        n_out = int((~df.loc[normal, s].between(*limits(s))).sum())
        ax.text(0.5, -0.27, f"축 밖: 평상시 전체 {n_out}행\n{outside_pre([s])}\n\n"
                f"평상시 99.5% 초과값:\n{pre_breaks(df[s] > df.loc[normal, s].quantile(0.995))}",
                transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=12)
        ax.set_xticks([0, 1], [f"평상시\n점 {N_PRE:,}개", f"직전 30분\n점 {N_PRE:,}개"])
        ax.set(title=label(s), ylim=limits(s), xlim=(-0.5, 1.5), ylabel=f"{s} 값 (중심화)")
    fig.suptitle("끊김 직전 30분과 평상시의 센서값 분포 (점 수를 같게 맞춤)", fontsize=17, fontweight="bold")
    save(fig, filename, GROUP_NOTE + f"\n점: 평상시는 {N_NORMAL:,}행 중 {N_PRE:,}행 무작위 표본(seed 0). "
         "박스·중앙값·IQR은 전체 행. " + AXIS + "\n" + UNIT)


def plot_pairs(sensors, filename):
    # (d) 센서 2개씩 산점도: 왼쪽 평상시 / 오른쪽 직전 (같은 축, 같은 점 수, 같은 진하기)
    pairs = list(combinations(sensors, 2))
    per_row = min(2, len(pairs))
    rows = int(np.ceil(len(pairs) / per_row))
    fig = plt.figure(figsize=(11 * per_row, 6 * rows), layout="constrained")
    subs = np.atleast_1d(fig.subfigures(rows, per_row, wspace=0.04, hspace=0.04)).ravel()
    for sub, (a, b) in zip(subs, pairs):
        axes = sub.subplots(1, 2, sharex=True, sharey=True)
        sub.suptitle(f"{a} x {b}", fontweight="bold")
        n_out = int((~(df.loc[sample.index, a].between(*limits(a))
                       & df.loc[sample.index, b].between(*limits(b)))).sum())
        for ax, points, color, title in [
                (axes[0], sample, GRAY, f"평상시 표본 {N_PRE:,}행\n축 밖 {n_out}행"),
                (axes[1], df[pre], ORANGE, f"직전 30분 {N_PRE:,}행\n축 밖 {outside_pre([a, b]).splitlines()[0]}")]:
            ax.scatter(points[a], points[b], s=12, color=color, alpha=0.35, lw=0, rasterized=True)
            ax.set(xlim=limits(a), ylim=limits(b), xlabel=label(a))
            ax.set_title(title, fontsize=13, fontweight="normal")
        axes[0].set_ylabel(label(b))
    save(fig, filename, GROUP_NOTE + f"\n평상시는 {N_NORMAL:,}행 중 {N_PRE:,}행 무작위 표본(seed 0). "
         "두 패널은 축·점 크기·투명도가 같음. " + AXIS + "\n" + UNIT)


# (e)의 사례 고르기: 센서값을 보지 않고, 직전 60분 기록이 빠짐없는 끊김 중 시간순으로 고르게 6건
eligible = [t for t in first if window(t, 60).sum() == 30]
CASES = [eligible[i] for i in np.linspace(0, len(eligible) - 1, 6).round().astype(int)]


def plot_flow(sensors, filename):
    # (e) 끊김 직전 60분 흐름
    fig, axes = plt.subplots(len(sensors), len(CASES), figsize=(18, 3.1 * len(sensors)),
                             sharex=True, sharey="row", layout="constrained", squeeze=False)
    for row, s in zip(axes, sensors):
        q1, med, q3 = df.loc[normal, s].quantile([0.25, 0.5, 0.75])
        lo, hi = limits(s)   # 한 번의 급등 때문에 나머지가 평평해지지 않게 (c)(d)와 같은 범위
        for ax, t in zip(row, CASES):
            w = df[window(t, 60)]
            minute = (w.time - t).dt.total_seconds() / 60
            ax.axhspan(q1, q3, color="#D9DCE1")
            ax.axhline(med, color=GRAY, ls="--", lw=1)
            ax.plot(minute, w[s], color=BLUE, marker="o", ms=3.5)
            at = df.loc[(df.time == t), s].iloc[0]
            over = w[s][~w[s].between(lo, hi)]
            if len(over):   # 축 밖 점은 위/아래 끝에 삼각형 + 최댓값 표기
                high = over.max() > hi
                ax.plot(minute[over.index], np.clip(over, lo, hi), ls="", color="black",
                        marker="^" if high else "v", ms=7, clip_on=False)
                ax.text(0.97, 0.95 if high else 0.05,
                        f"축 밖 {len(over)}점\n{'최대' if high else '최소'} {over.max() if high else over.min():.3g}",
                        transform=ax.transAxes, ha="right", va="top" if high else "bottom", fontsize=12)
            ax.plot(0, at, marker="x", color=ORANGE, ms=11, mew=2.5)
            ax.axvline(0, color=ORANGE, lw=1, ls=":")
        row[0].set_ylim(lo, hi)
        row[0].set_ylabel(f"{s}\n{NAME[s]}")
    for ax, t in zip(axes[0], CASES):
        ax.set_title(t.strftime("%m-%d %H:%M"))
    for ax in axes[-1]:
        ax.set_xlabel("끊김까지 (분)")
        ax.set_xticks([-60, -30, 0])
    fig.legend(handles=[Line2D([], [], color=BLUE, marker="o", label="직전 60분"),
                        Line2D([], [], color=ORANGE, marker="x", ls="", mew=2, label="끊김 행 값(참고용, 직전 아님)"),
                        Patch(color="#D9DCE1", label="평상시 IQR"),
                        Line2D([], [], color=GRAY, ls="--", label="평상시 중앙값")],
               loc="outside upper center", ncol=4, frameon=False)
    save(fig, filename,
         f"사례 6건: 직전 60분 30행이 모두 있는 첫 끊김 {len(eligible)}건 중 시간순 등간격 선택(센서값은 보지 않음). "
         f"6건은 전체 124건의 일부.\n평상시 N={N_NORMAL:,}행. 같은 행은 세로축 공통. 검은 삼각형 = 축 밖 값. " + AXIS + "\n" + UNIT)


# %% (c) 직전 30분 차이 상위 센서 분포 (분석.md 순위: x38, x10, x9, x39)
TOP = ["x38", "x10", "x9", "x39"]
plot_dist(TOP, "2026-12-08_c_직전vs평상시_분포_v01.png")

# %% (d) 상위 센서 2개씩 산점도
plot_pairs(TOP, "2026-12-08_d_센서쌍_산점도_v01.png")

# %% (e) 대표 끊김의 직전 60분 흐름
plot_flow(TOP, "2026-12-08_e_직전60분_흐름_v01.png")

# %% 내가 고른 센서로 다시 그리기: 아래 목록만 바꾸고 이 칸을 실행 (2개 이상, 4개 정도가 보기 좋음)
MY = ["x42", "x24"]

# x61은 끊김과 동시에 켜지는 정답 누출 신호라서 비교에서 뺀다. x28은 지종 번호.
assert len(MY) >= 2 and not {"x61", "x28", "y", "time"} & set(MY), "센서 2개 이상, x61/x28/y/time 제외"
tag = "_".join(MY)
plot_dist(MY, f"내센서_{tag}_분포.png")
plot_pairs(MY, f"내센서_{tag}_산점도.png")
plot_flow(MY, f"내센서_{tag}_흐름.png")
