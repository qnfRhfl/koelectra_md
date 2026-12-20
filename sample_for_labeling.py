# -*- coding: utf-8 -*-
"""
라벨링용 표본 추출.

reviews_sentences_<lang>.csv 에서 층화 추출해 labeling_sample_<lang>.csv 를 만든다.

층화 기준
  1) 연도 균등        금제 시계열 분석이라 모든 시기에서 모델 성능이 고르게 나와야 한다
  2) 문장 길이 3구간   짧은 문장("굿")이 표본을 독식하지 않도록 비중 고정
  3) 리뷰 극성 3구간   부정 문장이 충분히 들어가도록 (리뷰 단위 점수 기준)
제한
  - 동일 문장은 최대 MAX_DUP 개까지만 (중복 라벨링 낭비 방지)
  - 한 리뷰에서 최대 MAX_PER_REVIEW 문장까지만 (train/valid 누수 방지)

  python sample_for_labeling.py            # 기본 2500건씩
  python sample_for_labeling.py 3000
"""
import sys
import numpy as np
import pandas as pd

SRC = "/mnt/user-data/outputs/reviews_sentences_{lang}.csv"
TOTAL = int(sys.argv[1]) if len(sys.argv) > 1 else 2500
SEED = 2026
MAX_DUP = 2            # 같은 문장 최대 개수
MAX_PER_REVIEW = 2     # 한 리뷰에서 가져올 최대 문장 수
LEN_WEIGHTS = {"짧음": 0.25, "보통": 0.40, "김": 0.35}
POL_WEIGHTS = {"부정": 0.40, "중간": 0.20, "긍정": 0.40}


def polarity(row):
    """리뷰 단위 점수를 극성 3구간으로. 문장의 정답이 아니라 층화용 보조 변수일 뿐이다."""
    try:
        s = float(row["score"])
    except (ValueError, TypeError):
        return "중간"
    if row["source"] == "steam":          # 추천 1 / 비추천 0
        return "긍정" if s >= 1 else "부정"
    if s >= 4:                            # 구글 플레이 1~5점
        return "긍정"
    if s <= 2:
        return "부정"
    return "중간"


def allocate(weights, avail, total):
    """가중치대로 배분하되, 모자란 층의 몫은 여유 있는 층으로 넘긴다."""
    want = {k: int(round(total * w)) for k, w in weights.items()}
    short = 0
    for k in want:
        cap = avail.get(k, 0)
        if want[k] > cap:
            short += want[k] - cap
            want[k] = cap
    # 남은 몫 재분배
    while short > 0:
        room = {k: avail.get(k, 0) - want[k] for k in want}
        total_room = sum(v for v in room.values() if v > 0)
        if total_room <= 0:
            break
        for k in want:
            if room[k] <= 0:
                continue
            add = min(room[k], max(1, int(short * room[k] / total_room)))
            want[k] += add
            short -= add
            if short <= 0:
                break
    return want


def run(lang):
    rng = np.random.RandomState(SEED)
    d = pd.read_csv(SRC.format(lang=lang), encoding="utf-8-sig", dtype=str).fillna("")
    d["date"] = pd.to_datetime(d["date"], format="ISO8601", errors="coerce")
    d = d[d["date"].notna()].copy()
    n0 = len(d)

    # 중복 문장 상한
    d["_norm"] = d["sentence"].str.strip().str.lower()
    d = d.sample(frac=1, random_state=SEED)                       # 섞은 뒤 앞에서 N개만
    d = d[d.groupby("_norm").cumcount() < MAX_DUP]
    n1 = len(d)

    # 리뷰당 문장 상한
    d = d[d.groupby("review_id").cumcount() < MAX_PER_REVIEW]
    n2 = len(d)

    d["year"] = d["date"].dt.year
    d["slen"] = d["sentence"].str.len()
    q25, q75 = d["slen"].quantile([.25, .75])
    d["len_bucket"] = np.where(d["slen"] <= q25, "짧음",
                        np.where(d["slen"] >= q75, "김", "보통"))
    d["polarity"] = d.apply(polarity, axis=1)

    years = sorted(d["year"].unique())
    per_year = allocate({y: 1 / len(years) for y in years},
                        d.groupby("year").size().to_dict(), TOTAL)

    picked = []
    for y, n_y in per_year.items():
        dy = d[d["year"] == y]
        per_len = allocate(LEN_WEIGHTS, dy.groupby("len_bucket").size().to_dict(), n_y)
        for lb, n_l in per_len.items():
            dl = dy[dy["len_bucket"] == lb]
            per_pol = allocate(POL_WEIGHTS, dl.groupby("polarity").size().to_dict(), n_l)
            for pol, n_p in per_pol.items():
                dp = dl[dl["polarity"] == pol]
                if n_p > 0 and len(dp):
                    picked.append(dp.sample(n=min(n_p, len(dp)), random_state=SEED))

    s = pd.concat(picked, ignore_index=True)
    s = s.sample(frac=1, random_state=SEED).reset_index(drop=True)   # 라벨링 순서 무작위화

    out = pd.DataFrame({
        "sent_id": s["sent_id"],
        "lang": s["lang"],
        "source": s["source"],
        "date": s["date"].dt.strftime("%Y-%m-%d"),
        "polarity": s["polarity"],
        "sentence": s["sentence"],
        "label": "",
    })
    path = f"labeling_sample_{lang}.csv"
    out.to_csv(path, index=False, encoding="utf-8-sig")

    print(f"=== {lang} ===")
    print(f"  전체 {n0:,} -> 중복상한 {n1:,} -> 리뷰상한 {n2:,} -> 표본 {len(out):,}")
    print(f"  길이 경계: 짧음 <= {q25:.0f}자, 김 >= {q75:.0f}자")
    print("  연도별:", s.groupby("year").size().to_dict())
    print("  길이별:", s.groupby("len_bucket").size().to_dict())
    print("  극성별:", s.groupby("polarity").size().to_dict())
    print("  소스별:", s.groupby("source").size().to_dict())
    print(f"  -> {path}\n")
    return out


for lang in ("ko", "en"):
    run(lang)
