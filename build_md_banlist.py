# -*- coding: utf-8 -*-
"""
Yugipedia에서 마스터 듀얼 금제 데이터를 수집한다.

출력 3종:
  1) md_limit_regulation_filled.csv : 기존 CSV의 빈 '적용일'만 채움 (규모 등 다른 컬럼은 보존)
  2) md_limit_changes.csv           : 금제별 카드 변경 내역 (롱 포맷)
  3) md_limit_snapshot.csv          : --snapshot 옵션 시, 각 금제 시점의 전체 카드 상태

사용법:
  pip install requests beautifulsoup4
  python build_md_banlist.py md_limit_regulation.csv
  python build_md_banlist.py md_limit_regulation.csv --snapshot
"""
import csv, re, sys, time
import requests
from bs4 import BeautifulSoup

API = "https://yugipedia.com/api.php"
HEADERS = {"User-Agent": "MD-banlist-timeline/1.0 (student research project)"}
CATEGORY = "Category:Yu-Gi-Oh! Master Duel Forbidden & Limited Lists"
SLEEP = 0.5  # 서버 부담 최소화

MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June",
     "July", "August", "September", "October", "November", "December"], 1)}

TITLE_PAT = re.compile(r"^([A-Z][a-z]+)\s+(\d{4})\s+Lists \(Master Duel\)$")
DATE_PAT = re.compile(
    r"(?:effective date|in effect since)\s*:?\s*([A-Z][a-z]+)\s+(\d{1,2}),\s*(\d{4})", re.I)

# 영문 상태 -> 한글
STATUS = {
    "forbidden": "금지", "banned": "금지",
    "limited": "제한",
    "semi-limited": "준제한", "semi limited": "준제한",
    "unlimited": "무제한", "no longer on the list": "무제한",
}


def api(params):
    params.update(format="json", formatversion="2")
    r = requests.get(API, params=params, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return r.json()


def list_pages():
    titles, cont = [], {}
    while True:
        data = api({"action": "query", "list": "categorymembers",
                    "cmtitle": CATEGORY, "cmlimit": "500", **cont})
        titles += [p["title"] for p in data["query"]["categorymembers"]]
        if "continue" not in data:
            break
        cont = data["continue"]
    return sorted(t for t in titles if TITLE_PAT.match(t))


def norm_status(text):
    """'Old status(June 24, 2025)' 같은 괄호 제거 후 상태어만 추출"""
    t = re.sub(r"\(.*?\)", "", text or "").strip().lower()
    return STATUS.get(t, t)


def parse_page(title):
    """(적용일, [변경내역 dict...]) 반환"""
    data = api({"action": "parse", "page": title, "prop": "text"})
    html = data["parse"]["text"]
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text(" ", strip=True)

    date = None
    m = DATE_PAT.search(text)
    if m and m.group(1).capitalize() in MONTHS:
        date = f"{int(m.group(3)):04d}-{MONTHS[m.group(1).capitalize()]:02d}-{int(m.group(2)):02d}"

    changes = []
    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        if not rows:
            continue
        head = [th.get_text(" ", strip=True).lower()
                for th in rows[0].find_all(["th", "td"])]
        # 변경 테이블인지: old/new status 컬럼이 있어야 함
        def idx(*keys):
            for i, h in enumerate(head):
                if any(k in h for k in keys):
                    return i
            return None
        i_card, i_type = idx("card name", "card"), idx("card type", "type")
        i_rar, i_old, i_new = idx("rarity"), idx("old status", "old"), idx("new status", "new")
        if i_card is None or i_old is None or i_new is None:
            continue

        for tr in rows[1:]:
            cells = tr.find_all(["td", "th"])
            if len(cells) <= max(i_card, i_old, i_new):
                continue
            def cell(i):
                return cells[i].get_text(" ", strip=True) if i is not None and i < len(cells) else ""
            name = cell(i_card)
            if not name:
                continue
            changes.append({
                "카드명": name,
                "카드종류": cell(i_type),
                "레어도": cell(i_rar),
                "이전상태": norm_status(cell(i_old)),
                "변경상태": norm_status(cell(i_new)),
            })
    return date, changes


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    path = args[0] if args else "md_limit_regulation.csv"
    want_snapshot = "--snapshot" in sys.argv

    print("문서 목록 수집 중...")
    titles = list_pages()
    print(f"  {len(titles)}건")

    dates, all_changes = {}, []
    for n, title in enumerate(titles, 1):
        t = TITLE_PAT.match(title)
        year, month = int(t.group(2)), MONTHS[t.group(1)]
        try:
            date, changes = parse_page(title)
        except Exception as e:
            print(f"  [{n}/{len(titles)}] {title} 실패: {e}")
            continue
        if date:
            dates[(year, month)] = date
        for c in changes:
            all_changes.append({"연도": year, "월": month,
                                "적용일": date or "", **c})
        print(f"  [{n}/{len(titles)}] {title} -> {date}, 변경 {len(changes)}건")
        time.sleep(SLEEP)

    # 1) 적용일 병합
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    hit = 0
    for row in rows:
        if row.get("적용일"):
            continue
        month = int(str(row["월"]).split(",")[0])
        date = dates.get((int(row["연도"]), month))
        if date:
            row["적용일"] = date
            row["메모"] = (row.get("메모", "") + " / Yugipedia 자동수집").strip(" /")
            hit += 1
        else:
            print(f"  미매칭: {row['연도']}-{row['월']}")
    out1 = path.replace(".csv", "_filled.csv")
    with open(out1, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\n적용일 {hit}건 신규 -> {out1}")

    # 2) 변경 내역
    all_changes.sort(key=lambda c: (c["적용일"] or "9999", c["카드명"]))
    out2 = "md_limit_changes.csv"
    with open(out2, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["연도", "월", "적용일", "카드명",
                                          "카드종류", "레어도", "이전상태", "변경상태"])
        w.writeheader(); w.writerows(all_changes)
    print(f"변경 내역 {len(all_changes)}건 -> {out2}")

    # 3) 누적 스냅샷
    if want_snapshot:
        state, snap = {}, []
        keys = sorted({(c["적용일"], c["연도"], c["월"]) for c in all_changes if c["적용일"]})
        for date, year, month in keys:
            for c in all_changes:
                if c["적용일"] == date:
                    if c["변경상태"] == "무제한":
                        state.pop(c["카드명"], None)
                    else:
                        state[c["카드명"]] = c["변경상태"]
            for card, st in sorted(state.items()):
                snap.append({"적용일": date, "연도": year, "월": month,
                             "카드명": card, "상태": st})
        out3 = "md_limit_snapshot.csv"
        with open(out3, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=["적용일", "연도", "월", "카드명", "상태"])
            w.writeheader(); w.writerows(snap)
        print(f"스냅샷 {len(snap)}행 -> {out3}")
        print("  주의: 2022년 1월 출시 시점의 초기 리스트는 변경 내역에 없어 누락됨. "
              "초기 상태를 별도로 넣어야 완전한 스냅샷이 됨")


if __name__ == "__main__":
    main()
