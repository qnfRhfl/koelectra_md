# -*- coding: utf-8 -*-
"""
데이터 정제 리포트 + 학습 데이터 EDA + 금제 전후 키워드 분석.
analyze_banlist.py 와 같은 폴더에서 실행한다.
출력: csv/cleaning_report.txt, csv/keywords_banlist.csv,
      figs/fig5_train_eda.png, figs/fig6_keywords.png
"""
import os, re, math, collections
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

BASE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(BASE, "csv")
FIGS = os.path.join(BASE, "figs")
os.makedirs(FIGS, exist_ok=True)

# 한글 폰트. 윈도우는 맑은 고딕, 리눅스는 Noto CJK(.ttc 는 JP 이름으로 등록되지만
# 한글 글리프를 포함한다).
_names = {f.name for f in font_manager.fontManager.ttflist}
for cand in ["Malgun Gothic", "Noto Sans CJK KR", "NanumGothic",
             "AppleGothic", "Noto Sans CJK JP"]:
    if cand in _names:
        plt.rcParams["font.family"] = cand
        break
else:
    raise SystemExit("한글 폰트를 찾지 못했습니다.")
print("폰트:", plt.rcParams["font.family"])
plt.rcParams["axes.unicode_minus"] = False

LABELS = {0: "부정", 1: "긍정", 2: "중립", 3: "관계없음"}
COLORS = {"부정": "#d4553f", "긍정": "#3f7fd4", "중립": "#8a8f98", "관계없음": "#c9c7c0"}
WINDOWS = {"ko": 14, "en": 7}

def rd(name):
    return pd.read_csv(os.path.join(CSV, name), encoding="utf-8-sig")

out = []
def say(s=""):
    print(s)
    out.append(str(s))

# ----------------------------------------------------------------------
# A. 데이터 정제 리포트
# ----------------------------------------------------------------------
say("=" * 64)
say("A. 데이터 정제")
say("=" * 64)

for lang in ("ko", "en"):
    m = rd(f"reviews_merged_{lang}.csv")
    s = rd(f"reviews_sentences_{lang}.csv")
    m["date"] = pd.to_datetime(m["date"], format="ISO8601", errors="coerce")
    m["clen"] = m["content"].astype(str).str.len()

    say(f"\n[{lang}] 정제 후 리뷰 {len(m):,}건 / 문장 {len(s):,}건")
    say(f"  소스별: " + ", ".join(f"{k} {v:,}" for k, v in m.groupby('source').size().items()))
    say(f"  기간: {m['date'].min().date()} ~ {m['date'].max().date()}")
    say("  결측치 점검")
    say(f"    본문 빈 값      : {int((m['content'].astype(str).str.strip()=='').sum())}건")
    say(f"    날짜 파싱 실패  : {int(m['date'].isna().sum())}건")
    say(f"    중복 review_id  : {int(m.duplicated(subset=['source','review_id']).sum())}건")
    say("  리뷰 길이(문자) 분포")
    q = m["clen"].describe()
    say(f"    평균 {q['mean']:.1f} / 중앙값 {q['50%']:.0f} / 최소 {q['min']:.0f} / 최대 {q['max']:.0f}")
    for n in (5, 10, 20):
        c = int((m["clen"] < n).sum())
        say(f"    {n}자 미만: {c:,}건 ({c/len(m)*100:.1f}%)")
    sl = s["sentence"].astype(str).str.len()
    say(f"  문장 길이: 평균 {sl.mean():.1f}자, 2자 미만 제거 적용")
    say(f"    (참고) 문장 중 10자 미만 {int((sl<10).sum()):,}개 "
        f"= 전체의 {(sl<10).mean()*100:.1f}%")

say("""
정제 규칙
  1) 본문이 빈 리뷰 제거
  2) (source, lang, review_id) 중복 제거
  3) 날짜를 ISO8601 로 파싱, 실패분은 금제 전후 분석에서 제외
  4) 문장 분리 후 2자 미만 조각 제거
     - 과제 예시는 '10자 이하 제거'지만 이 과제는 문장 단위 분류이므로
       '노잼', '갓겜', '망겜' 같은 2~3자 문장이 그 자체로 유효한 감성 신호다.
       10자 기준을 쓰면 위 비율만큼의 문장이 사라지고, 그 중 상당수가
       가장 명확한 극성 표현이라 기준을 2자로 낮췄다.""")

# ----------------------------------------------------------------------
# B. 학습 데이터 EDA
# ----------------------------------------------------------------------
say("\n" + "=" * 64)
say("B. 학습 데이터 EDA (라벨링 표본)")
say("=" * 64)

tr = {}
for lang in ("ko", "en"):
    d = rd(f"labeling_sample_{lang}.csv")
    d["final"] = d["label"].fillna(d["ai_label"])
    d = d[d["final"].notna()].copy()
    d["final"] = d["final"].astype(int)
    d["name"] = d["final"].map(LABELS)
    d["date"] = pd.to_datetime(d["date"], format="ISO8601", errors="coerce")
    d["year"] = d["date"].dt.year
    d["slen"] = d["sentence"].astype(str).str.len()
    tr[lang] = d
    n_h = int(d["label"].notna().sum())
    say(f"\n[{lang}] 학습 데이터 {len(d):,}문장 (사람 {n_h:,} / AI {len(d)-n_h:,})")
    vc = d["name"].value_counts()
    for k in ["부정", "긍정", "중립", "관계없음"]:
        say(f"    {k:<5} {vc.get(k,0):>5,}  ({vc.get(k,0)/len(d)*100:4.1f}%)")
    cross = pd.crosstab(d["polarity"], d["name"])
    pol = d[d["name"].isin(["부정", "긍정"])]
    mism = ((pol["polarity"] == "긍정") & (pol["name"] == "부정")) | \
           ((pol["polarity"] == "부정") & (pol["name"] == "긍정"))
    say(f"    리뷰 극성과 문장 라벨 불일치: {mism.sum():,}/{len(pol):,} = {mism.mean()*100:.1f}%")
    say("    교차표\n" + cross.to_string().replace("\n", "\n    "))

fig, ax = plt.subplots(2, 2, figsize=(13, 9))
order = ["부정", "긍정", "중립", "관계없음"]

a = ax[0, 0]
w = 0.38
for i, lang in enumerate(("ko", "en")):
    v = [(tr[lang]["name"] == k).mean() * 100 for k in order]
    a.bar([x + (i - .5) * w for x in range(4)], v, w,
          label={"ko": "한국어", "en": "영어"}[lang],
          color=["#d4553f", "#3f7fd4"][i], alpha=.9)
    for x, y in zip(range(4), v):
        a.text(x + (i - .5) * w, y + .6, f"{y:.1f}", ha="center", fontsize=9)
a.set_xticks(range(4)); a.set_xticklabels(order)
a.set_ylabel("비율 (%)"); a.set_title("① 학습 데이터 라벨 분포", fontweight="bold")
a.legend(); a.grid(axis="y", alpha=.3)

a = ax[0, 1]
for lang, c in (("ko", "#d4553f"), ("en", "#3f7fd4")):
    d = tr[lang]
    g = d.groupby("year")["name"].apply(lambda s: (s == "부정").mean() * 100)
    n = d.groupby("year").size()
    g = g[n >= 20]
    a.plot(g.index, g.values, "o-", color=c, label={"ko": "한국어", "en": "영어"}[lang])
a.set_xticks(sorted({int(y) for lang in ("ko", "en") for y in tr[lang]["year"].dropna().unique()}))
a.set_ylabel("부정 비율 (%)"); a.set_title("② 학습 데이터의 연도별 부정 비율", fontweight="bold")
a.legend(); a.grid(alpha=.3)

a = ax[1, 0]
d = tr["ko"]
bins = [0, 15, 30, 60, 10 ** 6]
names = ["~15자", "16~30자", "31~60자", "61자~"]
d["bucket"] = pd.cut(d["slen"], bins, labels=names)
ct = pd.crosstab(d["bucket"], d["name"], normalize="index")[order] * 100
bottom = [0] * len(ct)
for k in order:
    a.bar(range(len(ct)), ct[k], .6, bottom=bottom, label=k, color=COLORS[k])
    bottom = [b + v for b, v in zip(bottom, ct[k])]
a.set_xticks(range(len(ct))); a.set_xticklabels(ct.index, fontsize=9)
a.set_ylabel("비율 (%)"); a.set_title("③ 문장 길이별 라벨 구성 (한국어)", fontweight="bold")
a.legend(fontsize=8, ncol=2); a.set_ylim(0, 100)

a = ax[1, 1]
rows = []
for lang in ("ko", "en"):
    d = tr[lang]
    for pol in ("긍정", "부정"):
        sub = d[d["polarity"] == pol]
        if len(sub) < 20:
            continue
        rows.append(((lang, pol), [(sub["name"] == k).mean() * 100 for k in order]))
bottom = [0] * len(rows)
for j, k in enumerate(order):
    vals = [r[1][j] for r in rows]
    a.bar(range(len(rows)), vals, .6, bottom=bottom, label=k, color=COLORS[k])
    bottom = [b + v for b, v in zip(bottom, vals)]
a.set_xticks(range(len(rows)))
a.set_xticklabels([f"{'한국어' if l=='ko' else '영어'}\n{p} 리뷰" for (l, p), _ in rows], fontsize=9)
a.set_ylabel("비율 (%)"); a.set_ylim(0, 100)
a.set_title("④ 리뷰 극성별 문장 라벨 구성", fontweight="bold")
a.legend(fontsize=8, ncol=2)

plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig5_train_eda.png"), dpi=150)
plt.close()
say("\n-> figs/fig5_train_eda.png")

# ----------------------------------------------------------------------
# C. 금제 전후 키워드 분석 (로그 오즈비)
# ----------------------------------------------------------------------
say("\n" + "=" * 64)
say("C. 금제 전후 부정 문장 키워드 비교 (로그 오즈비)")
say("=" * 64)

lr = rd("md_limit_regulation_v2.csv")
lr["적용일"] = pd.to_datetime(lr["적용일"])
dates = lr["적용일"].tolist()

KO_STOP = set("""그냥 진짜 너무 정말 그리고 하지만 근데 그래서 이게 저게 거의 좀 더 잘 안 못 수
있다 없다 하는 하고 해서 한다 합니다 입니다 같다 같은 것 거 게 때 등 및 또 또한 제가 내가 나는
이건 이거 그거 저는 우리 때문 통해 위해 대한 라고 에서 으로 에게 부터 까지 보다 처럼 만큼
게임 유희왕 마스터 마듀 듀얼 카드 덱
무료 무료로 제품 받은 받았 리뷰 스팀 구글 플레이""".split())
# 스팀이 붙이는 "제품을 무료로 받았습니다" 고지문이 특정 구간에 몰려 상위를 차지하므로 제외.
# 욕설은 집계에는 남기지 않고 표기에서만 뺀다.
KO_SWEAR = set("시발 씨발 병신 개같 존나 지랄 좆같".split())
# 한국어는 어절 단위라 "최적화가/최적화좀/최적화"가 따로 세어진다. 흔한 조사만 떼어 합친다.
JOSA = ("으로써", "으로서", "에서는", "에게는", "이라는", "라는", "으로", "에서", "에게",
        "부터", "까지", "보다", "처럼", "만큼", "이나", "라도", "은", "는", "이", "가",
        "을", "를", "의", "에", "도", "만", "과", "와", "로", "랑")

def strip_josa(w):
    for j in JOSA:
        if len(w) - len(j) >= 2 and w.endswith(j):
            return w[: -len(j)]
    return w
EN_STOP = set("""the a an and or but if then than that this these those is are was were be been being
it its i you he she they we my your his her their our me him them us do does did not no yes so very
just really too much many more most some any all can could would should will shall may might must
of to in on at by for with from as about into over after before between out up down off again
game yugioh master duel card cards one get got like really even still also""".split())

def tokens(text, lang):
    t = str(text).lower()
    if lang == "en":
        ws = re.findall(r"[a-z']{3,}", t)
        return [w for w in ws if w not in EN_STOP]
    ws = [strip_josa(w) for w in re.findall(r"[가-힣]{2,}", t)]
    return [w for w in ws if len(w) >= 2 and w not in KO_STOP and w not in KO_SWEAR]

def logodds(cnt_a, cnt_b, prior, min_n=25, top=14):
    na, nb = sum(cnt_a.values()), sum(cnt_b.values())
    n0 = sum(prior.values())
    res = []
    for w in set(cnt_a) | set(cnt_b):
        if prior[w] < min_n:
            continue
        a0 = prior[w]
        ya, yb = cnt_a[w] + a0, cnt_b[w] + a0
        d = math.log(ya / (na + n0 - ya)) - math.log(yb / (nb + n0 - yb))
        var = 1 / ya + 1 / yb
        res.append((w, d / math.sqrt(var), cnt_a[w], cnt_b[w]))
    res.sort(key=lambda r: r[1])
    return res[-top:][::-1], res[:top]

rows_out = []
fig, ax = plt.subplots(1, 2, figsize=(14, 8))
for i, lang in enumerate(("ko", "en")):
    p = rd(f"predictions_{lang}.csv")
    p["date"] = pd.to_datetime(p["date"], format="ISO8601", errors="coerce")
    p = p[p["date"].notna() & (p["pred"] == 0)]          # 부정 문장만
    win = pd.Timedelta(days=WINDOWS[lang])
    inwin = pd.Series(False, index=p.index)
    for d0 in dates:
        inwin |= (p["date"] >= d0) & (p["date"] <= d0 + win)
    A, B = p[inwin], p[~inwin]
    say(f"\n[{lang}] 금제 직후 부정문장 {len(A):,} vs 평시 부정문장 {len(B):,} (중복 제거 전)")

    # 같은 문구를 여러 사람이 복붙한 밈 리뷰가 한 단어를 수백 번 부풀린다.
    # 그래서 문장을 중복 제거하고, 한 문장 안에서 같은 단어는 1 로만 센다(문서빈도).
    A = A.drop_duplicates(subset=["sentence"])
    B = B.drop_duplicates(subset=["sentence"])
    ca = collections.Counter(w for s in A["sentence"] for w in set(tokens(s, lang)))
    cb = collections.Counter(w for s in B["sentence"] for w in set(tokens(s, lang)))
    prior = ca + cb
    up, down = logodds(ca, cb, prior)

    say("  금제 직후에 몰리는 말")
    for w, z, na_, nb_ in up:
        say(f"    {w:<14} z={z:+6.2f}  직후 {na_:>5} / 평시 {nb_:>6}")
        rows_out.append({"lang": lang, "구분": "금제직후", "키워드": w,
                         "z": round(z, 2), "직후": na_, "평시": nb_})
    say(f"  (중복 제거 후: 직후 {len(A):,} / 평시 {len(B):,})")
    say("  평시에 몰리는 말")
    for w, z, na_, nb_ in down:
        say(f"    {w:<14} z={z:+6.2f}  직후 {na_:>5} / 평시 {nb_:>6}")
        rows_out.append({"lang": lang, "구분": "평시", "키워드": w,
                         "z": round(z, 2), "직후": na_, "평시": nb_})

    a = ax[i]
    # 양방향: 위쪽은 금제 직후에 몰리는 말, 아래쪽은 평시에 몰리는 말
    pick = down[:10][::-1] + [None] + up[:10][::-1]
    ys, labs, vals, cols = [], [], [], []
    for j, r in enumerate(pick):
        if r is None:
            labs.append(""); vals.append(0); cols.append("none"); ys.append(j)
            continue
        w, z, _, _ = r
        labs.append(w); vals.append(z); ys.append(j)
        cols.append("#d4553f" if z > 0 else "#3f7fd4")
    a.barh(ys, vals, color=cols, alpha=.9, height=.72)
    a.set_yticks(ys); a.set_yticklabels(labs, fontsize=11)
    a.axvline(0, color="#141413", lw=1)
    lim = max(abs(v) for v in vals) * 1.25
    a.set_xlim(-lim, lim)
    a.text(lim * .96, len(pick) - 1.2, "금제 직후", ha="right", fontsize=11,
           color="#d4553f", fontweight="bold")
    a.text(-lim * .96, .2, "평시", ha="left", fontsize=11,
           color="#3f7fd4", fontweight="bold")
    a.set_xlabel("로그 오즈비 z")
    a.set_title(f"{'한국어' if lang=='ko' else '영어'} 부정 문장의 특징어 (창 ±{WINDOWS[lang]}일)",
                fontweight="bold")
    a.grid(axis="x", alpha=.3)

plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig6_keywords.png"), dpi=150)
plt.close()
say("\n-> figs/fig6_keywords.png")

pd.DataFrame(rows_out).to_csv(os.path.join(CSV, "keywords_banlist.csv"),
                              index=False, encoding="utf-8-sig")
with open(os.path.join(CSV, "cleaning_report.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(out))
say("-> csv/keywords_banlist.csv, csv/cleaning_report.txt")
