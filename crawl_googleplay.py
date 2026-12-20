# -*- coding: utf-8 -*-
"""
구글 플레이 마스터 듀얼 한국어 리뷰 수집.

  pip install google-play-scraper
  python crawl_googleplay.py

- 중단해도 다시 실행하면 이어받음 (기존 CSV의 review_id를 건너뜀)
- 500건마다 저장하므로 중간에 끊겨도 데이터는 남음
"""
import csv, os, time
from google_play_scraper import reviews, Sort

APP_ID = "jp.konami.masterduel"
OUT = "reviews_googleplay_ko.csv"
PER_PAGE = 200      # 구글 플레이 한 번에 최대치
SLEEP = 1.0         # 요청 간격
SAVE_EVERY = 500
TARGET = 60000      # 목표치. 도달하면 중단

FIELDS = ["source", "review_id", "date", "score", "content", "thumbs_up", "app_version"]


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


def main():
    seen, total = load_seen()
    print(f"기존 {total}건에서 이어받음")

    token, buf, empty_streak = None, [], 0
    while total + len(buf) < TARGET:
        try:
            result, token = reviews(
                APP_ID, lang="ko", country="kr",
                sort=Sort.NEWEST, count=PER_PAGE,
                continuation_token=token,
            )
        except Exception as e:
            print(f"요청 실패: {e} — 10초 후 재시도")
            time.sleep(10)
            continue

        if not result:
            empty_streak += 1
            if empty_streak >= 2:
                print("더 이상 리뷰 없음")
                break
            time.sleep(5)
            continue
        empty_streak = 0

        for r in result:
            rid = r.get("reviewId")
            if not rid or rid in seen:
                continue
            seen.add(rid)
            at = r.get("at")
            buf.append({
                "source": "googleplay",
                "review_id": rid,
                "date": at.strftime("%Y-%m-%d %H:%M:%S") if at else "",
                "score": r.get("score", ""),
                "content": (r.get("content") or "").replace("\n", " ").strip(),
                "thumbs_up": r.get("thumbsUpCount", 0),
                "app_version": r.get("reviewCreatedVersion") or "",
            })

        if len(buf) >= SAVE_EVERY:
            append(buf)
            total += len(buf)
            print(f"  누적 {total}건")
            buf = []

        if token is None:
            print("마지막 페이지 도달")
            break
        time.sleep(SLEEP)

    if buf:
        append(buf)
        total += len(buf)
    print(f"\n완료: 총 {total}건 -> {OUT}")


if __name__ == "__main__":
    main()
