# -*- coding: utf-8 -*-
"""
LLM API 로 라벨링 표본을 1차 라벨링한다. (표준 라이브러리만 사용)

결과는 label 이 아니라 ai_label / ai_conf 컬럼에 넣는다.
최종 label 은 사람이 확인하면서 채운다  ->  label_tool.py --review

준비: API 키를 환경변수에 넣는다
    PowerShell:  $env:GEMINI_API_KEY = "키"
    cmd:         set GEMINI_API_KEY=키
    (OPENAI_API_KEY 도 쓸 수 있다)

실행
    python auto_label.py csv/labeling_sample_ko.csv --limit 40   # 먼저 40건만 시험
    python auto_label.py csv/labeling_sample_ko.csv              # 전체
    python auto_label.py csv/labeling_sample_en.csv
"""
import csv, json, os, re, sys, time, urllib.error, urllib.request

BASE = os.path.dirname(os.path.abspath(__file__))
BATCH = 20          # 한 번에 보낼 문장 수
SLEEP = 1.0         # 요청 간격(초)
MAX_RETRY = 4

LABEL_NAMES = {0: "부정", 1: "긍정", 2: "중립", 3: "관계없음"}

RULES_OLD = """(구버전 프롬프트 — 부정 편향이 있어 더는 쓰지 않는다)"""

RULES = """너는 유희왕 마스터 듀얼 게임 리뷰의 '문장'을 4가지로 분류한다.

0 = 부정   게임·운영·메타·과금·서버를 **탓하는** 말.
           비난, 불평, 고쳐달라는 요구, 명백한 고장·장애·결제오류·계정소실 신고
1 = 긍정   만족, 칭찬, 추천
2 = 중립   게임 얘기지만 탓하지도 칭찬하지도 않는 것.
           사실·상황 서술, 정보 전달, 룰·공략 질문, 순수 기능 요청,
           장단점 병렬, 본인의 실력 부족이나 적응의 어려움
3 = 관계없음  게임에 대한 평가가 아닌 것

가장 중요한 원칙: **게임을 탓하고 있는가**가 0과 2를 가른다.
부정적인 분위기가 조금 느껴진다는 이유로 0을 주지 마라. 탓하지 않으면 2다.
2(중립)는 흔한 라벨이다. 전체의 15~20%는 2가 나오는 것이 정상이다.

판정 순서 (위에서부터, 걸리는 데서 멈춘다)
1) 마스터 듀얼 얘기가 아니면 -> 3
2) 게임을 탓하거나 고치라고 요구하면 -> 0
3) 만족·칭찬·추천이면 -> 1
4) 2와 3이 둘 다 있으면 -> 글쓴이가 하려는 말의 핵심 쪽. 팽팽하면 2
5) 나머지는 전부 -> 2

세부 규칙
- 난이도·복잡함: 주어가 '나'이고 서술로 끝나면 2.
  "겁나 어렵네" "얼마전에 입문했는데 너무 어려워요" "뭐가뭔지 하나도 모르겠네" -> 2
  게임을 탓하면 0. "진입장벽을 이따위로 만들어놨다" "뉴비 배려가 없다" -> 0
  난이도에 다른 불만이 얹히면 0. "걍 어렵고 재미없음" -> 0
- 질문은 세 가지로 나뉜다
  수사의문문(불만) -> 0   "금제 똑바로 안하냐" "이게 게임이냐" "보상을 왜 안줘"
  고장을 전제한 질문 -> 0  "계정 복구 어떻게 하나요"
  정보·룰 질문 -> 2       "대상 면역이면 드라군 파괴는 대상이 아닌거야?" "초기화 어떻게 하나요"
- 고장·오류: 버그·튕김·결제 오류·계정 소실 같은 명백한 장애는 0.
  단순한 불편이나 개인적 느낌은 2.
- 요청·건의: 불만이 같이 있으면 0, 순수 요청이면 2.
  "카드 확대 크게 해주세요" -> 2 / "글씨 작아서 눈아픔, 키워라" -> 0
  문맥이 잘린 "해결바랍니다" "빨리 고쳐줘요" 는 문제를 전제하므로 0
- 반어·비꼼은 겉말이 아니라 속뜻으로. 비추천 맥락의 "갓겜ㅋㅋ" -> 0
- 카드명·덱명을 반복 나열하면 메타 불만이므로 0 ("우라라, 증G, 지명자, 우라라…")
  단, 자기 콤보를 순서대로 설명하는 전개 서술은 2
- 게임사·개발자·덱 별명으로 하는 욕은 0 (콘마이, jotnami, 타피오카 등)
- 문맥 없는 짧은 말: 게임 평가로 읽히면 0/1, 아니면 3
  "굿" "존잼" -> 1 / "망겜" -> 0 / "선녀" "저.." "무서워요" -> 3
- 애니 대사·정형 밈 -> 3 ("듀얼이다" "This is Duel" "문열어!")
- 문장이 중간에서 잘린 조각은 내용이 남아 있으면 그대로, 판단 불가면 3

확신도(conf)
- 규칙에 딱 들어맞으면 0.9 이상
- 0과 2 사이에서 망설여지면 0.5 이하로 낮게 적어라. 사람이 그것만 골라 다시 본다.

출력 형식: JSON 배열만. 설명 금지.
[{"i": 1, "label": 0, "conf": 0.9}, {"i": 2, "label": 3, "conf": 0.5}]
i 는 입력에 붙은 번호, label 은 0~3 정수, conf 는 0~1."""

_UNUSED = """너는 유희왕 마스터 듀얼 게임 리뷰의 '문장'을 4가지로 분류한다.

0 = 부정   게임·운영·메타·과금·서버에 대한 불만, 비판, 문제 제기
1 = 긍정   만족, 칭찬, 추천
2 = 중립   게임 얘기지만 감정이 없는 것. 사실 전달, 질문, 설명, 순수 요청, 장단점 병렬
3 = 관계없음  게임 평가가 아닌 것. 애니 대사·밈, 인사, 본인 신변, 의미 없는 문자열

판정 순서 (위에서부터, 걸리는 데서 멈춘다)
1) 마스터 듀얼 얘기가 아니면 -> 3
2) 긍정 요소와 부정 요소가 둘 다 있으면 -> 글쓴이가 하려는 말의 핵심 쪽. 팽팽하면 2
3) 불만만 -> 0 / 칭찬만 -> 1 / 둘 다 없음 -> 2

반드시 지킬 세부 규칙
- 고장·오류·장애 보고는 감정 표현이 없어도 0
  예) "계정을 불러올 수 없습니다", "버그가 한 달째 안 고쳐짐", "배터리가 금방 닳습니다"
- 요청·건의는 불만이 같이 있으면 0, 순수 요청이면 2
  예) "소환 제한 좀, 너무 심하잖아요" -> 0 / "카드 확대 크게 해주세요" -> 2
  문맥이 잘려 나간 "해결바랍니다", "빨리 고쳐줘요" 는 문제를 전제하므로 0
- 반어·비꼼은 겉말이 아니라 속뜻으로. 비추천 맥락의 "갓겜ㅋㅋ" -> 0
- 카드명·덱명을 반복 나열하는 문장은 메타 불만이므로 0
  예) "우라라, 증G, 지명자, 우라라…"
  단, 자기 콤보를 순서대로 설명하는 전개 서술은 2
- 덱·게임사·개발자 별명으로 하는 욕은 0 (콘마이, jotnami, 타피오카 등)
- 문맥 없는 짧은 말: 게임 평가로 읽히면 0/1, 아니면 3
  "굿" "존잼" -> 1 / "망겜" -> 0 / "선녀" "저.." "무서워요" -> 3
- 애니 대사·정형 밈 -> 3  ("듀얼이다", "This is Duel", "문열어!")
- 문장이 중간에서 잘린 조각은 내용이 남아 있으면 그대로, 판단 불가면 3

출력 형식: JSON 배열만. 설명 금지.
[{"i": 1, "label": 0, "conf": 0.9}, {"i": 2, "label": 3, "conf": 0.5}]
i 는 입력에 붙은 번호, label 은 0~3 정수, conf 는 0~1 확신도.
확신이 낮으면 conf 를 낮게 적어라. 사람이 그것만 골라 다시 본다."""


# ------------------------------------------------------------------ 공급자
def http_json(url, payload=None, headers=None, timeout=120):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data else "GET",
                                 headers={"Content-Type": "application/json",
                                          **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


class Gemini:
    name = "Gemini"

    def __init__(self, key, model=None):
        self.key = key
        self.model = model or self._pick_model()
        print(f"  모델: {self.model}")

    def _pick_model(self):
        """사용 가능한 모델을 직접 물어서 고른다 (모델명은 자주 바뀐다)"""
        url = f"https://generativelanguage.googleapis.com/v1beta/models?key={self.key}&pageSize=200"
        try:
            ms = http_json(url).get("models", [])
        except Exception as e:
            print(f"  모델 목록 조회 실패({e}) — 기본값 사용")
            return "models/gemini-flash-latest"
        usable = [m["name"] for m in ms
                  if "generateContent" in (m.get("supportedGenerationMethods") or [])]
        for want in ("flash-latest", "flash"):
            for n in usable:
                if want in n and "thinking" not in n and "image" not in n:
                    return n
        if usable:
            return usable[0]
        return "models/gemini-flash-latest"

    def ask(self, prompt):
        m = self.model if self.model.startswith("models/") else "models/" + self.model
        url = f"https://generativelanguage.googleapis.com/v1beta/{m}:generateContent?key={self.key}"
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
        }
        d = http_json(url, body)
        return d["candidates"][0]["content"]["parts"][0]["text"]


class OpenAI:
    name = "OpenAI"

    def __init__(self, key, model=None):
        self.key = key
        self.model = model or "gpt-4o-mini"
        print(f"  모델: {self.model}")

    def ask(self, prompt):
        d = http_json("https://api.openai.com/v1/chat/completions",
                      {"model": self.model, "temperature": 0,
                       "response_format": {"type": "json_object"},
                       "messages": [
                           {"role": "system",
                            "content": "JSON 객체 {\"items\":[...]} 로만 답한다."},
                           {"role": "user", "content": prompt}]},
                      {"Authorization": "Bearer " + self.key})
        return d["choices"][0]["message"]["content"]


KEY_FILE = os.path.join(BASE, "api_key.txt")


def protect_key_file():
    """api_key.txt 가 깃허브에 올라가지 않도록 .gitignore 에 넣어 둔다."""
    gi = os.path.join(BASE, ".gitignore")
    try:
        cur = open(gi, encoding="utf-8").read() if os.path.exists(gi) else ""
        if "api_key.txt" not in cur:
            with open(gi, "a", encoding="utf-8") as f:
                if cur and not cur.endswith("\n"):
                    f.write("\n")
                f.write("# API 키 - 절대 커밋하지 말 것\napi_key.txt\n.env\n")
            print("  .gitignore 에 api_key.txt 를 추가했습니다 (깃허브 유출 방지)")
    except Exception:
        pass


def read_key_file():
    """api_key.txt 또는 .env 에서 키를 읽는다. 형식은 둘 다 받는다.
         AIzaSy...              (키만 한 줄)
         GEMINI_API_KEY=AIzaSy...
    """
    for path in (KEY_FILE, os.path.join(BASE, ".env")):
        if not os.path.exists(path):
            continue
        for line in open(path, encoding="utf-8-sig"):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, _, val = line.partition("=")
            if val:
                name, val = name.strip().upper(), val.strip().strip('"').strip("'")
            else:
                name, val = "", line.strip().strip('"').strip("'")
            if not val:
                continue
            if name in ("GEMINI_API_KEY", "GOOGLE_API_KEY") or (not name and val.startswith("AIza")):
                return "gemini", val, os.path.basename(path)
            if name == "OPENAI_API_KEY" or (not name and val.startswith("sk-")):
                return "openai", val, os.path.basename(path)
            if not name:
                return "gemini", val, os.path.basename(path)
    return None, None, None


def make_client(model=None):
    # 1) 환경변수
    for env in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        if os.environ.get(env):
            print(f"  키: 환경변수 {env}")
            return Gemini(os.environ[env].strip(), model)
    if os.environ.get("OPENAI_API_KEY"):
        print("  키: 환경변수 OPENAI_API_KEY")
        return OpenAI(os.environ["OPENAI_API_KEY"].strip(), model)

    # 2) 키 파일
    kind, key, src = read_key_file()
    if key:
        print(f"  키: {src}")
        protect_key_file()
        return Gemini(key, model) if kind == "gemini" else OpenAI(key, model)

    # 3) 직접 입력 -> 파일로 저장해 다음부터 안 묻는다
    print("\nAPI 키를 찾지 못했습니다.")
    print("Gemini 키는 https://aistudio.google.com/apikey 에서 만듭니다.\n")
    try:
        typed = input("여기에 키를 붙여넣고 엔터 (건너뛰려면 그냥 엔터) > ").strip()
    except EOFError:
        typed = ""
    if not typed:
        return None
    try:
        with open(KEY_FILE, "w", encoding="utf-8") as f:
            f.write(typed + "\n")
        print(f"  {KEY_FILE} 에 저장했습니다. 다음부터는 안 물어봅니다.")
    except Exception as e:
        print("  파일 저장 실패:", e)
    protect_key_file()
    return OpenAI(typed, model) if typed.startswith("sk-") else Gemini(typed, model)


# ------------------------------------------------------------------ 파싱
def parse_items(text):
    """모델이 돌려준 JSON 에서 {i, label, conf} 목록을 뽑는다."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.M).strip()
    try:
        d = json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"\[.*\]", t, re.S)
        if not m:
            return []
        d = json.loads(m.group(0))
    if isinstance(d, dict):
        for k in ("items", "results", "labels", "data"):
            if isinstance(d.get(k), list):
                d = d[k]
                break
        else:
            d = [d]
    out = []
    for x in d:
        if not isinstance(x, dict):
            continue
        try:
            i = int(x["i"]); lab = int(x["label"])
        except (KeyError, ValueError, TypeError):
            continue
        if lab not in LABEL_NAMES:
            continue
        try:
            conf = float(x.get("conf", 0.5))
        except (ValueError, TypeError):
            conf = 0.5
        out.append((i, lab, max(0.0, min(1.0, conf))))
    return out


# ------------------------------------------------------------------ 파일
def resolve(path):
    for c in (path, os.path.join(BASE, path),
              os.path.join(BASE, "csv", os.path.basename(path))):
        if os.path.exists(c):
            return c
    return path


def load(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        fields = list(r.fieldnames or [])
        rows = [dict(x) for x in r]
    for c in ("label", "topic", "ai_label", "ai_conf"):
        if c not in fields:
            fields.append(c)
        for row in rows:
            row.setdefault(c, "")
            if row[c] is None:
                row[c] = ""
    return fields, rows


def save(path, fields, rows):
    import tempfile
    d = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader(); w.writerows(rows)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


# ------------------------------------------------------------------ 본체
def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    def opt(name, default=None):
        for a in sys.argv[1:]:
            if a.startswith("--" + name + "="):
                return a.split("=", 1)[1]
        return default
    limit = int(opt("limit", "0") or 0)
    model = opt("model")

    path = resolve(args[0]) if args else os.path.join(BASE, "csv", "labeling_sample_ko.csv")
    if not os.path.exists(path):
        print("파일이 없습니다:", path); return

    print("대상:", path)
    client = make_client(model)
    if client is None:
        print("\nAPI 키가 없습니다. 아래처럼 넣고 다시 실행하세요.\n")
        print('  PowerShell :  $env:GEMINI_API_KEY = "여기에_키"')
        print("  cmd        :  set GEMINI_API_KEY=여기에_키")
        print("\nGemini 키는 https://aistudio.google.com/apikey 에서 만듭니다.")
        return

    redo = "--redo" in sys.argv
    fields, rows = load(path)
    if redo:
        # 확정된 label 은 건드리지 않고, 나머지의 AI 라벨만 지우고 다시 매긴다
        n = 0
        for r in rows:
            if not str(r["label"]).strip() and str(r["ai_label"]).strip():
                r["ai_label"] = ""; r["ai_conf"] = ""; n += 1
        print(f"  --redo: 확정 안 된 {n}건의 기존 AI 라벨을 지웠습니다 "
              f"(확정분 {sum(1 for r in rows if str(r['label']).strip())}건은 보존)")
    todo = [i for i, r in enumerate(rows)
            if not str(r["ai_label"]).strip() and not str(r["label"]).strip()
            and str(r.get("sentence", "")).strip()]
    if limit:
        todo = todo[:limit]
    print(f"  전체 {len(rows)}행 / 이번에 처리할 것 {len(todo)}행\n")
    if not todo:
        print("할 일이 없습니다."); return

    done = fail = 0
    t0 = time.time()
    for s in range(0, len(todo), BATCH):
        chunk = todo[s:s + BATCH]
        listing = "\n".join(f'{n+1}. {rows[i]["sentence"]}' for n, i in enumerate(chunk))
        prompt = f"{RULES}\n\n아래 {len(chunk)}개 문장을 분류하라.\n\n{listing}"

        items = []
        for attempt in range(MAX_RETRY):
            try:
                items = parse_items(client.ask(prompt))
                if items:
                    break
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", "replace")[:200]
                print(f"    HTTP {e.code}: {body}")
                if e.code in (429, 500, 503):
                    time.sleep(5 * (attempt + 1)); continue
                if e.code in (400, 401, 403):
                    print("    키나 모델 설정 문제로 보입니다. 중단합니다."); save(path, fields, rows); return
            except Exception as e:
                print(f"    실패({attempt+1}): {type(e).__name__} {e}")
                time.sleep(3 * (attempt + 1))

        got = {i for i, _, _ in items}
        for n, lab, conf in items:
            if 1 <= n <= len(chunk):
                r = rows[chunk[n - 1]]
                r["ai_label"] = str(lab)
                r["ai_conf"] = f"{conf:.2f}"
                done += 1
        fail += len(chunk) - len([1 for n in got if 1 <= n <= len(chunk)])

        save(path, fields, rows)
        el = time.time() - t0
        pct = (s + len(chunk)) / len(todo) * 100
        eta = el / max(1, s + len(chunk)) * (len(todo) - s - len(chunk))
        print(f"  {s+len(chunk)}/{len(todo)} ({pct:.0f}%)  성공 {done} 실패 {fail}  "
              f"남은시간 약 {eta/60:.0f}분")
        time.sleep(SLEEP)

    # 요약
    from collections import Counter
    c = Counter(r["ai_label"] for r in rows if str(r["ai_label"]).strip())
    print("\n=== 결과 ===")
    for k in ("0", "1", "2", "3"):
        print(f"  {LABEL_NAMES[int(k)]:<5} {c.get(k,0)}")
    lows = sum(1 for r in rows if r["ai_conf"] and float(r["ai_conf"]) < 0.7)
    print(f"  확신 0.7 미만: {lows}건  <- 이것부터 확인하면 된다")
    print(f"\n-> {path}")
    print("다음:  python label_tool.py " + os.path.basename(path) + " --review")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        print("\n[오류] 아래를 그대로 보내 주세요\n")
        traceback.print_exc()
        try:
            input("\n엔터 > ")
        except Exception:
            pass
