# -*- coding: utf-8 -*-
"""
스팀 마스터 듀얼 한국어 리뷰 수집 (공식 리뷰 API, 커서 페이징).

  pip install requests
  python crawl_steam.py

구글 플레이 수집 결과와 같은 컬럼 구조로 저장한다.
"""
import csv, os, time
import requests

APP_ID = 1449850                 # Yu-Gi-Oh! Master Duel
OUT = "reviews_steam_ko.csv"
SLEEP = 1.0
SAVE_EVERY = 500

# 끝 슬래시 유무 / 한국어 코드 조합을 시작할 때 시험해 보고 되는 것을 쓴다
URL_CANDIDATES = [
    f"https://store.steampowered.com/appreviews/{APP_ID}",
    f"https://store.steampowered.com/appreviews/{APP_ID}/",
]
LANG_CANDIDATES = ["koreana", "korean"]

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    "Accept": "application/json, text/plain, */*",
})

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


def fetch(url, language, cursor):
    """한 페이지 요청. (data, 진단문자열) 반환. 실패 시 data는 None"""
    params = {
        "json": 1,
        "filter": "recent",
        "language": language,
        "num_per_page": 100,
        "review_type": "all",
        "purchase_type": "all",
        "cursor": cursor,
    }
    r = SESSION.get(url, params=params, timeout=20, allow_redirects=True)
    info = f"status={r.status_code} final_url={r.url}"
    try:
        return r.json(), info
    except Exception:
        head = r.text[:200].replace("\n", " ")
        return None, f"{info} JSON아님 본문앞부분={head!r}"


def warm_up():
    """상점 페이지를 먼저 열어 세션 쿠키(browserid, sessionid 등)를 받아둔다.
    쿠키 없이 appreviews를 치면 스팀이 메인 페이지로 리다이렉트한다."""
    try:
        r = SESSION.get(f"https://store.steampowered.com/app/{APP_ID}/",
                        timeout=20, allow_redirects=True)
        names = sorted(SESSION.cookies.get_dict().keys())
        print(f"쿠키 준비: status={r.status_code} cookies={names or '없음'}")
        SESSION.headers["Referer"] = f"https://store.steampowered.com/app/{APP_ID}/"
    except Exception as e:
        print(f"쿠키 준비 실패: {type(e).__name__}: {e}")
    time.sleep(1)


def probe():
    """되는 URL/언어 조합을 찾는다"""
    warm_up()
    print("=== 접속 조합 시험 ===")
    for url in URL_CANDIDATES:
        for lang in LANG_CANDIDATES:
            try:
                data, info = fetch(url, lang, "*")
            except Exception as e:
                print(f"  {url} / {lang} -> 예외 {type(e).__name__}: {e}")
                time.sleep(2)
                continue
            n = len(data.get("reviews", [])) if data else 0
            print(f"  {url} / {lang} -> {info if data is None else f'{info} 리뷰 {n}건'}")
            if data and data.get("success") == 1 and n > 0:
                print(f"  => 사용: {url} / language={lang}\n")
                return url, lang
            time.sleep(2)
    return None, None


def main():
    import datetime as dt
    url, language = probe()
    if not url:
        print("모든 조합 실패. 위 진단 내용을 공유해 주세요.")
        return

    seen, total = load_seen()
    print(f"기존 {total}건에서 이어받음")

    cursor, buf, fails = "*", [], 0
    while True:
        try:
            data, info = fetch(url, language, cursor)
        except Exception as e:
            data, info = None, f"예외 {type(e).__name__}: {e}"

        if data is None:
            fails += 1
            print(f"요청 실패({fails}): {info}")
            if fails >= 5:
                print("5회 연속 실패. 중단합니다.")
                break
            time.sleep(10)
            continue
        fails = 0

        if data.get("success") != 1:
            print(f"API가 성공을 반환하지 않음: {str(data)[:300]}")
            break

        batch = data.get("reviews", [])
        if not batch:
            print("더 이상 리뷰 없음")
            break

        for rv in batch:
            rid = str(rv.get("recommendationid", ""))
            if not rid or rid in seen:
                continue
            seen.add(rid)
            ts = rv.get("timestamp_created")
            buf.append({
                "source": "steam",
                "review_id": rid,
                "date": dt.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S") if ts else "",
                # 스팀은 별점이 없고 추천/비추천이라 1/0으로 기록 (구글 플레이의 1~5와 의미가 다름)
                "score": 1 if rv.get("voted_up") else 0,
                "content": (rv.get("review") or "").replace("\n", " ").strip(),
                "thumbs_up": rv.get("votes_up", 0),
                "app_version": "",
            })

        if len(buf) >= SAVE_EVERY:
            append(buf)
            total += len(buf)
            print(f"  누적 {total}건")
            buf = []

        next_cursor = data.get("cursor")
        if not next_cursor or next_cursor == cursor:
            print("마지막 페이지 도달")
            break
        # requests가 알아서 인코딩하므로 여기서 quote를 걸면 이중 인코딩이 되어 깨진다
        cursor = next_cursor
        time.sleep(SLEEP)

    if buf:
        append(buf)
        total += len(buf)
    print(f"\n완료: 총 {total}건 -> {OUT}")


if __name__ == "__main__":
    main()
