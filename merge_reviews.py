# -*- coding: utf-8 -*-
"""
수집한 리뷰를 언어별로 합치고, 현황 점검 -> 문장 분리 -> 학습용 파일 내보내기까지 처리한다.

한국어는 KoELECTRA, 영어는 DeBERTa-v3 로 따로 학습하므로 언어별로 파일을 나눠서 만든다.

입력 (있는 것만 자동으로 찾는다)
  reviews_steam_ko.csv / reviews_steam_en.csv
  reviews_googleplay_ko.csv / reviews_googleplay_en.csv

출력
  reviews_merged_<lang>.csv      리뷰 단위 (중복 제거)
  reviews_sentences_<lang>.csv   문장 단위 + 빈 label 컬럼   (--sentences)
  reviews_<lang>_labeled.txt     학습용 탭 구분 파일          (--export)

  pip install pandas
  python merge_reviews.py --sentences
  # 라벨링을 마친 뒤
  python merge_reviews.py --export
"""
import glob, os, re, sys
import pandas as pd

COLS = ["source", "lang", "review_id", "date", "score", "content",
        "thumbs_up", "app_version", "hours_played"]

# 긍정/부정/중립/관계없음
LABEL_NAMES = {0: "부정", 1: "긍정", 2: "중립", 3: "관계없음"}


def infer_lang(path):
    m = re.search(r"_(ko|en)\.csv$", os.path.basename(path))
    return m.group(1) if m else "ko"


def load_all():
    frames = []
    for path in sorted(glob.glob("reviews_steam_*.csv") +
                       glob.glob("reviews_googleplay_*.csv")):
        if "merged" in path or "sentences" in path:
            continue
        df = pd.read_csv(path, encoding="utf-8-sig", dtype=str).fillna("")
        for c in COLS:
            if c not in df.columns:
                df[c] = ""
        # 예전에 받은 파일에는 lang 컬럼이 없으므로 파일명에서 채운다
        df.loc[df["lang"].str.strip() == "", "lang"] = infer_lang(path)
        print(f"  {path}: {len(df)}건")
        frames.append(df[COLS])
    if not frames:
        return pd.DataFrame(columns=COLS)
    return pd.concat(frames, ignore_index=True)


# 한국어: 종결어미 + 문장부호. 더 정확히 하려면 pip install kss 후 kss.split_sentences 사용
# '다' 뒤에서 자를 때 '무엇보다 / ~마다 / ~부터' 같은 조사를 문장 끝으로 오인하지 않도록 예외를 둔다.
# (예외가 없으면 "선공이 무엇보다 / 중요한데..." 처럼 문장이 중간에서 잘린다)
KO_SPLIT = re.compile(r"(?<=[.!?…~])\s+|(?<!보다)(?<!마다)(?<!부터)(?<=다)\s+(?=[가-힣])|\n+")
# 영어: 문장부호 뒤 공백
EN_SPLIT = re.compile(r"(?<=[.!?…])\s+|\n+")


def split_sentences(text, lang, min_len=2):
    pat = EN_SPLIT if lang == "en" else KO_SPLIT
    parts = [p.strip() for p in pat.split(str(text)) if p and p.strip()]
    return [p for p in parts if len(p) >= min_len]


def report(df, lang):
    print(f"\n{'='*40}\n[{lang}] 리뷰 {len(df):,}건\n{'='*40}")
    print("소스별:")
    print(df.groupby("source").size().to_string())
    print(f"\n기간: {df['date'].min()} ~ {df['date'].max()}")
    print("\n연도별:")
    print(df.groupby(df["date"].dt.year).size().to_string())
    print("\n리뷰 길이(문자):")
    print(df["char_len"].describe().round(1).to_string())
    for n in (10, 20, 50):
        c = int((df["char_len"] >= n).sum())
        print(f"  {n}자 이상: {c:,}건 ({c/len(df)*100:.1f}%)")

    total_sent = int(df["n_sent"].sum())
    print(f"\n건수 점검")
    print(f"  리뷰 단위 : {len(df):,}")
    print(f"  문장 단위 : {total_sent:,}")
    for target in (25000, 50000):
        print(f"  {target:,} 기준 : 리뷰 {'충족' if len(df)>=target else '미달'} / "
              f"문장 {'충족' if total_sent>=target else '미달'}")
    return total_sent


def main():
    print("파일 읽는 중...")
    df = load_all()
    if df.empty:
        print("데이터가 없습니다. reviews_*.csv 파일을 같은 폴더에 두세요.")
        return

    before = len(df)
    df = df[df["content"].str.strip() != ""]
    df = df.drop_duplicates(subset=["source", "lang", "review_id"])
    print(f"\n중복/빈 내용 제거: {before:,} -> {len(df):,}건")

    # 스팀은 "2026-11-08", 구글 플레이는 "2026-11-08 10:00:00" 이라 형식이 섞인다.
    # 형식을 지정하지 않으면 pandas 가 첫 행 기준으로 하나만 추론해 나머지를 NaT 로 날린다.
    df["date"] = pd.to_datetime(df["date"], format="ISO8601", errors="coerce")
    bad = int(df["date"].isna().sum())
    if bad:
        print(f"  날짜 파싱 실패 {bad}건")

    df["char_len"] = df["content"].str.len()
    df["n_sent"] = df.apply(lambda r: len(split_sentences(r["content"], r["lang"])), axis=1)

    grand_sent = 0
    for lang, sub in df.groupby("lang"):
        out = f"reviews_merged_{lang}.csv"
        sub.to_csv(out, index=False, encoding="utf-8-sig")
        grand_sent += report(sub, lang)
        print(f"-> {out}")

        if "--sentences" in sys.argv:
            rows = []
            for r in sub.itertuples():
                for i, s in enumerate(split_sentences(r.content, lang)):
                    rows.append({
                        "sent_id": f"{r.source}_{r.lang}_{r.review_id}_{i}",
                        "source": r.source, "lang": r.lang,
                        "review_id": r.review_id, "date": r.date,
                        "score": r.score, "sentence": s,
                        "label": "",     # 0=부정 1=긍정 2=중립 3=관계없음
                    })
            sp = f"reviews_sentences_{lang}.csv"
            pd.DataFrame(rows).to_csv(sp, index=False, encoding="utf-8-sig")
            print(f"-> {sp} ({len(rows):,}문장)")

        if "--export" in sys.argv:
            sp = f"reviews_sentences_{lang}.csv"
            if not os.path.exists(sp):
                print(f"  {sp} 가 없어 내보내기를 건너뜀 (먼저 --sentences 실행)")
                continue
            sdf = pd.read_csv(sp, encoding="utf-8-sig", dtype=str).fillna("")
            sdf = sdf[sdf["label"].str.strip() != ""]
            if sdf.empty:
                print(f"  {sp} 에 라벨이 아직 없음 — 내보내기를 건너뜀")
                continue
            # 학습 코드가 읽는 형식: 탭 구분, 컬럼명 document / label
            exp = pd.DataFrame({
                "document": sdf["sentence"].str.replace(r"[\t\r\n]+", " ", regex=True),
                "label": sdf["label"].astype(int),
            })
            ep = f"reviews_{lang}_labeled.txt"
            exp.to_csv(ep, sep="\t", index=False, encoding="utf-8")
            print(f"-> {ep} ({len(exp):,}문장)")
            print("   라벨 분포: " + ", ".join(
                f"{LABEL_NAMES.get(k, k)}={v}" for k, v in exp["label"].value_counts().sort_index().items()))

    print(f"\n전체 문장 합계: {grand_sent:,}")


if __name__ == "__main__":
    main()
