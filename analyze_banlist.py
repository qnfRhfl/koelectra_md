# -*- coding: utf-8 -*-
"""
금제 전후 여론 변화 분석 + EDA 그림

입력 (csv/ 폴더)
    predictions_ko.csv, predictions_en.csv     콜랩 추론 결과
    md_limit_regulation_v2.csv                 금제 69회

출력 (figs/ 폴더와 csv/)
    fig1_label_dist.png      라벨 분포
    fig2_monthly.png         월별 감성 추이
    fig3_banlist_effect.png  금제 전후 부정 비율 변화
    fig4_size_effect.png     금제 규모별 효과
    banlist_effect.csv       금제별 전후 수치 (보고서 표용)

    pip install pandas matplotlib scipy
    python analyze_banlist.py
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(BASE, "csv")
FIG = os.path.join(BASE, "figs")
os.makedirs(FIG, exist_ok=True)

LABELS = {0: "부정", 1: "긍정", 2: "중립", 3: "관계없음"}
# 금제 전후 며칠을 볼 것인가. 언어마다 데이터 밀도가 달라 따로 준다.
#   영어는 월 800건대로 촘촘해 ±7일이면 69회 중 64회를 쓸 수 있다.
#   한국어는 최근이 얇아 ±7일로는 표본 부족이 35회라, ±14일이 낫다.
WINDOWS = {"ko": 14, "en": 7}
MIN_N = 30           # 구간당 최소 문장 수. 이보다 적으면 그 금제는 제외

# 한글 폰트
for f in ("Malgun Gothic", "AppleGothic", "NanumGothic", "DejaVu Sans"):
    try:
        matplotlib.rc("font", family=f)
        break
    except Exception:
        continue
matplotlib.rcParams["axes.unicode_minus"] = False

C = {"부정": "#d4553f", "긍정": "#3f7fd4", "중립": "#8a8f98", "관계없음": "#c9ccd1"}


def find(name):
    for d in (CSV, BASE):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    return None


def load_predictions():
    frames = []
    for lang in ("ko", "en"):
        p = find(f"predictions_{lang}.csv")
        if not p:
            print(f"  predictions_{lang}.csv 없음 — 건너뜀")
            continue
        d = pd.read_csv(p, encoding="utf-8-sig")
        d["lang"] = lang
        d["date"] = pd.to_datetime(d["date"], format="ISO8601", errors="coerce")
        d = d[d["date"].notna()]
        if "pred_name" not in d.columns:
            d["pred_name"] = d["pred"].map(LABELS)
        print(f"  predictions_{lang}.csv: {len(d):,}문장 "
              f"({d['date'].min().date()} ~ {d['date'].max().date()})")
        frames.append(d)
    if not frames:
        sys.exit("추론 결과가 없습니다. 콜랩에서 predictions_*.csv 를 받아 csv/ 에 넣으세요.")
    return pd.concat(frames, ignore_index=True)


def load_banlist():
    p = find("md_limit_regulation_v2.csv")
    if not p:
        sys.exit("md_limit_regulation_v2.csv 가 없습니다.")
    b = pd.read_csv(p, encoding="utf-8-sig")
    b["적용일"] = pd.to_datetime(b["적용일"], format="ISO8601", errors="coerce")
    b = b[b["적용일"].notna()].sort_values("적용일").reset_index(drop=True)
    print(f"  금제 {len(b)}회 ({b['적용일'].min().date()} ~ {b['적용일'].max().date()})")
    return b


# ---------------------------------------------------------------- 그림
def fig_label_dist(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, lang in zip(axes, ("ko", "en")):
        sub = df[df["lang"] == lang]
        if sub.empty:
            ax.axis("off"); continue
        vc = sub["pred_name"].value_counts()
        order = [k for k in ["부정", "긍정", "중립", "관계없음"] if k in vc.index]
        vals = [vc[k] for k in order]
        ax.bar(order, vals, color=[C[k] for k in order])
        tot = sum(vals)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:,}\n{v/tot*100:.1f}%", ha="center", va="bottom", fontsize=9)
        ax.set_title(f"{'한국어' if lang=='ko' else '영어'}  n={tot:,}")
        ax.set_ylim(0, max(vals) * 1.22)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("문장 분류 결과 분포", fontsize=13)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig1_label_dist.png", dpi=140)
    print("  -> fig1_label_dist.png")


def fig_monthly(df, ban):
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for ax, lang in zip(axes, ("ko", "en")):
        sub = df[df["lang"] == lang]
        if sub.empty:
            ax.axis("off"); continue
        m = sub.groupby([sub["date"].dt.to_period("M"), "pred_name"]).size().unstack(fill_value=0)
        rel = m[[c for c in ["부정", "긍정", "중립"] if c in m.columns]]
        ratio = rel.div(rel.sum(axis=1).replace(0, np.nan), axis=0) * 100
        x = ratio.index.to_timestamp()
        for col in ratio.columns:
            ax.plot(x, ratio[col], label=col, color=C[col], lw=1.8)
        for d in ban["적용일"]:
            ax.axvline(d, color="#000", alpha=0.07, lw=1)
        ax.set_ylabel("비율 (%)")
        ax.set_title(f"{'한국어' if lang=='ko' else '영어'} 월별 감성 추이  (세로선 = 금제)")
        ax.legend(loc="upper right", ncol=3, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig2_monthly.png", dpi=140)
    print("  -> fig2_monthly.png")


# ---------------------------------------------------------------- 금제 효과
def banlist_effect(df, ban, lang, window=None):
    """금제마다 전후 WINDOW 일의 부정 비율을 비교한다.
    다른 금제가 창 안에 끼어들면 그 금제는 제외한다 (효과가 섞이므로)."""
    W = window or WINDOWS.get(lang, 14)
    sub = df[(df["lang"] == lang) & (df["pred_name"].isin(["부정", "긍정", "중립"]))]
    dates = list(ban["적용일"])
    rows = []
    for _, r in ban.iterrows():
        d = r["적용일"]
        lo, hi = d - pd.Timedelta(days=W), d + pd.Timedelta(days=W)
        # 창 안에 다른 금제가 있는가
        clash = [x for x in dates if x != d and lo <= x <= hi]
        before = sub[(sub["date"] >= lo) & (sub["date"] < d)]
        after = sub[(sub["date"] > d) & (sub["date"] <= hi)]
        rows.append({
            "적용일": d.date(), "창": W, "변경건수": r.get("변경건수", np.nan),
            "강화건수": r.get("강화건수", np.nan),
            "전_n": len(before), "후_n": len(after),
            "전_부정%": (before["pred_name"] == "부정").mean() * 100 if len(before) else np.nan,
            "후_부정%": (after["pred_name"] == "부정").mean() * 100 if len(after) else np.nan,
            "창겹침": len(clash),
        })
    e = pd.DataFrame(rows)
    e["변화"] = e["후_부정%"] - e["전_부정%"]
    e["사용"] = (e["전_n"] >= MIN_N) & (e["후_n"] >= MIN_N) & (e["창겹침"] == 0)
    return e


def fig_effect(eff, lang, ax):
    use = eff[eff["사용"]].copy()
    if use.empty:
        ax.text(.5, .5, "표본 부족으로 분석 불가", ha="center", va="center")
        ax.axis("off"); return None
    x = pd.to_datetime(use["적용일"])
    col = ["#d4553f" if v > 0 else "#3f7fd4" for v in use["변화"]]
    ax.bar(x, use["변화"], width=18, color=col)
    ax.axhline(0, color="#333", lw=.8)
    ax.set_ylabel("부정 비율 변화 (%p)")
    ax.set_title(f"{'한국어' if lang=='ko' else '영어'} — 금제 전후 "
                 f"{WINDOWS.get(lang,14)}일 (사용 {len(use)}/{len(eff)}회)")
    ax.spines[["top", "right"]].set_visible(False)
    return use


def main():
    print("데이터 읽는 중...")
    df = load_predictions()
    ban = load_banlist()

    print("\n그림 그리는 중...")
    fig_label_dist(df)
    fig_monthly(df, ban)

    print("\n금제 효과 분석...")
    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    allout = []
    for ax, lang in zip(axes, ("ko", "en")):
        if df[df["lang"] == lang].empty:
            ax.axis("off"); continue
        eff = banlist_effect(df, ban, lang)
        eff["lang"] = lang
        allout.append(eff)
        use = fig_effect(eff, lang, ax)
        n_use = int(eff["사용"].sum())
        print(f"\n[{lang}] 전체 {len(eff)}회 중 분석 가능 {n_use}회")
        print(f"   제외: 표본부족 {int(((eff['전_n']<MIN_N)|(eff['후_n']<MIN_N)).sum())}회, "
              f"창겹침 {int((eff['창겹침']>0).sum())}회")
        if n_use >= 3:
            u = eff[eff["사용"]]
            print(f"   부정 비율 변화 평균 {u['변화'].mean():+.2f}%p "
                  f"(중앙값 {u['변화'].median():+.2f}%p)")
            print(f"   줄어든 금제 {int((u['변화']<0).sum())}회 / 늘어난 금제 {int((u['변화']>0).sum())}회")
            try:
                from scipy import stats
                t = stats.wilcoxon(u["전_부정%"], u["후_부정%"])
                print(f"   윌콕슨 부호순위 검정 p={t.pvalue:.4f} "
                      f"({'유의함' if t.pvalue < 0.05 else '유의하지 않음'})")
            except Exception as e:
                print("   (검정 생략:", e, ")")
            if u["강화건수"].notna().any() and len(u) >= 6:
                med = u["강화건수"].median()
                big, small = u[u["강화건수"] > med], u[u["강화건수"] <= med]
                print(f"   큰 금제(강화>{med:.0f}) {len(big)}회 평균 {big['변화'].mean():+.2f}%p / "
                      f"작은 금제 {len(small)}회 평균 {small['변화'].mean():+.2f}%p")
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig3_banlist_effect.png", dpi=140)
    print("\n  -> fig3_banlist_effect.png")

    if allout:
        out = pd.concat(allout, ignore_index=True)
        p = os.path.join(CSV, "banlist_effect.csv")
        out.to_csv(p, index=False, encoding="utf-8-sig")
        print(f"  -> {p}")

        # 규모와 효과의 관계
        u = out[out["사용"]]
        if len(u) >= 6 and u["강화건수"].notna().any():
            fig, ax = plt.subplots(figsize=(7, 4.6))
            for lang, mk in (("ko", "o"), ("en", "^")):
                s = u[u["lang"] == lang]
                if len(s):
                    ax.scatter(s["강화건수"], s["변화"], marker=mk, s=42, alpha=.75,
                               label="한국어" if lang == "ko" else "영어")
            ax.axhline(0, color="#333", lw=.8)
            ax.set_xlabel("강화 건수 (금지 + 제한)")
            ax.set_ylabel("부정 비율 변화 (%p)")
            ax.set_title("금제 규모와 여론 변화")
            ax.legend(); ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout(); fig.savefig(f"{FIG}/fig4_size_effect.png", dpi=140)
            print("  -> fig4_size_effect.png")
            for lang in ("ko", "en"):
                s = u[u["lang"] == lang]
                if len(s) >= 5:
                    r = np.corrcoef(s["강화건수"], s["변화"])[0, 1]
                    print(f"  [{lang}] 강화건수와 변화의 상관 r={r:+.3f}")

    print("\n=== 위약 검정 (금제일이 특별한지 확인) ===")
    print("  금제와 겹치지 않는 무작위 날짜로 같은 계산을 해 본다.")
    print("  둘이 구분되지 않으면 '금제 효과'가 아니라 그냥 시간 흐름이다.")
    rng = np.random.default_rng(42)
    bd = list(ban["적용일"])
    for lang in ("ko", "en"):
        sub = df[(df["lang"] == lang) & (df["pred_name"].isin(["부정", "긍정", "중립"]))]
        if sub.empty:
            continue
        W = WINDOWS.get(lang, 14)
        # 월별 추세 — 전체적으로 부정이 늘고 있는 중이면 전후 비교가 그 영향을 받는다
        m = sub.groupby(sub["date"].dt.to_period("M")).agg(
            neg=("pred_name", lambda x: (x == "부정").mean() * 100),
            n=("pred_name", "size"))
        m = m[m["n"] >= MIN_N]
        try:
            from scipy import stats as st
            sl, _, _, pv, _ = st.linregress(np.arange(len(m)), m["neg"])
            print(f"\n  [{lang}] 월별 부정 추세 {sl:+.3f}%p/월 (p={pv:.4f})"
                  f" {'— 추세 있음, 해석 주의' if pv < .05 else '— 뚜렷한 추세 없음'}")
        except Exception:
            pass

        lo_all, hi_all = sub["date"].min(), sub["date"].max()
        days = pd.date_range(lo_all + pd.Timedelta(days=W), hi_all - pd.Timedelta(days=W))
        cand = [x for x in days if not any(abs((x - b).days) <= W for b in bd)]
        deltas = []
        for x in rng.choice(cand, size=min(400, len(cand)), replace=False):
            x = pd.Timestamp(x)
            lo, hi = x - pd.Timedelta(days=W), x + pd.Timedelta(days=W)
            b = sub[(sub["date"] >= lo) & (sub["date"] < x)]
            a = sub[(sub["date"] > x) & (sub["date"] <= hi)]
            if len(b) >= MIN_N and len(a) >= MIN_N:
                deltas.append((a["pred_name"] == "부정").mean() * 100
                              - (b["pred_name"] == "부정").mean() * 100)
        deltas = np.array(deltas)
        eff = banlist_effect(df, ban, lang)
        realv = eff[eff["사용"]]["변화"]
        if len(deltas) > 5 and len(realv) > 2:
            print(f"       위약 {len(deltas)}건 평균 {deltas.mean():+.2f}%p / "
                  f"실제 금제 {len(realv)}건 평균 {realv.mean():+.2f}%p")
            try:
                from scipy import stats as st
                t = st.mannwhitneyu(realv, deltas)
                print(f"       차이 검정 p={t.pvalue:.4f} -> "
                      f"{'금제일 고유 효과로 볼 수 있다' if t.pvalue < .05 else '위약과 구분되지 않는다'}")
            except Exception:
                pass

    print("\n=== 창 크기 민감도 (결론이 창 길이에 휘둘리는지 확인) ===")
    print(f"  {'창':>5} {'언어':>4} {'사용':>5} {'평균변화':>9} {'중앙값':>8}")
    for W in (7, 10, 14, 21):
        for lang in ("ko", "en"):
            if df[df["lang"] == lang].empty:
                continue
            e = banlist_effect(df, ban, lang, window=W)
            u = e[e["사용"]]
            if len(u) < 3:
                print(f"  ±{W:>3}일 {lang:>4} {len(u):>5}  (표본 부족)")
                continue
            print(f"  ±{W:>3}일 {lang:>4} {len(u):>5} {u['변화'].mean():>+8.2f}%p "
                  f"{u['변화'].median():>+7.2f}%p")

    print(f"\n그림은 {FIG} 에 저장했습니다.")


if __name__ == "__main__":
    main()
