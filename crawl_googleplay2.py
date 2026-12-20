# -*- coding: utf-8 -*-
"""
구글 플레이 리뷰 추가 수집 (별점별 / 정렬별 분할 크롤링).

구글 플레이는 한 질의당 페이징 상한이 있어서, 한 번에 쭉 긁으면 7천 건 언저리에서 끊긴다.
별점(1~5)과 정렬(최신/평점/관련도)을 조합해 여러 갈래로 나눠 긁으면
각 갈래가 자기 상한을 따로 가지므로 총 수집량이 크게 늘어난다.

기존 reviews_googleplay_ko.csv 가 있으면 이어서 추가하고, 중복은 review_id로 거른다.

  pip install google-play-scraper
  python crawl_googleplay2.py
"""
import csv, os, time
from google_play_scraper import reviews, Sort

APP_ID = "jp.konami.masterduel"

# 영어 리뷰를 받으려면 아래 두 줄을 LANG="en", COUNTRY="us" 로 바꾼다
LANG = "en"
COUNTRY = "us"

OUT = f"reviews_googleplay_{LANG}.csv"
PER_PAGE = 200
SLEEP = 0.8
TARGET = 60000

FIELDS = ["source", "lang", "review_id", "date", "score", "content",
          "thumbs_up", "app_version"]

# (정렬, 별점) 조합. 별점 None = 전체
STREAMS = []
for sort in (Sort.NEWEST, Sort.RATING, Sort.MOST_RELEVANT):
    STREAMS.append((sort, None))
    for s in (1, 2, 3, 4, 5):
        STREAMS.append((sort, s))


def load_seen():
    if not os.path.exists(OUT):
        return set(), 0
    with open(OUT, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return {r["review_id"] for r in rows}, len(rows)


def append(rows):
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


def run_stream(sort, score, seen):
    """한 갈래를 끝까지 긁는다. 새로 얻은 행 수를 반환"""
    label = f"{sort.name if hasattr(sort,'name') else sort} / 별점 {score or '전체'}"
    token, buf, gained, fails = None, [], 0, 0

    while True:
        try:
            kwargs = dict(lang=LANG, country=COUNTRY, sort=sort, count=PER_PAGE,
                          continuation_token=token)
            if score is not None:
                kwargs["filter_score_with"] = score
            result, token = reviews(APP_ID, **kwargs)
        except Exception as e:
            fails += 1
            print(f"    실패({fails}): {type(e).__name__}: {e}")
            if fails >= 3:
                break
            time.sleep(5)
            continue
        fails = 0

        if not result:
            break

        for r in result:
            rid = r.get("reviewId")
            if not rid or rid in seen:
                continue
            seen.add(rid)
            at = r.get("at")
            buf.append({
                "source": "googleplay",
                "lang": LANG,
                "review_id": rid,
                "date": at.strftime("%Y-%m-%d %H:%M:%S") if at else "",
                "score": r.get("score", ""),
                "content": (r.get("content") or "").replace("\n", " ").strip(),
                "thumbs_up": r.get("thumbsUpCount", 0),
                "app_version": r.get("reviewCreatedVersion") or "",
            })

        if len(buf) >= 500:
            append(buf)
            gained += len(buf)
            print(f"    {label}: +{gained}")
            buf = []

        if token is None:
            break
        time.sleep(SLEEP)

    if buf:
        append(buf)
        gained += len(buf)
    print(f"  {label}: 신규 {gained}건")
    return gained


def main():
    seen, total = load_seen()
    print(f"기존 {total}건에서 시작\n")

    for sort, score in STREAMS:
        if total >= TARGET:
            print("목표치 도달")
            break
        total += run_stream(sort, score, seen)
        print(f"  -> 누적 {total}건\n")

    print(f"완료: 총 {total}건 -> {OUT}")


if __name__ == "__main__":
    main()
