# -*- coding: utf-8 -*-
"""
리뷰 문장 라벨링 도구 (한국어/영어 공용)

labeling_sample_ko.csv / labeling_sample_en.csv 를 열어 키보드로 라벨을 찍는다.
매 라벨마다 파일에 저장하므로 아무 때나 닫아도 된다. 다시 열면 이어서 한다.

실행
    python label_tool.py                      # 파일 선택 창
    python label_tool.py csv/labeling_sample_ko.csv
    python label_tool.py csv/labeling_sample_en.csv --topic

옵션
    --topic    부정(0)을 찍으면 주제(메타/과금/운영/서버·버그/기타)를 이어서 묻는다

단축키
    0 부정   1 긍정   2 중립   3 관계없음
    / 보류(?)        u 되돌리기      ← → 이동      Space 안 찍은 다음 문장으로
    g  번호로 이동    p 리뷰 극성 보기(권장하지 않음)    Ctrl+S 저장    Esc 종료
"""
import csv, os, sys, tempfile

LABELS = {"0": "부정", "1": "긍정", "2": "중립", "3": "관계없음"}
TOPICS = {"1": "메타", "2": "과금", "3": "운영", "4": "서버/버그", "5": "기타"}

# 윈도우 콘솔은 기본 인코딩이 cp949 라 일부 글자에서 UnicodeEncodeError 가 난다.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


BASE = os.path.dirname(os.path.abspath(__file__))   # 이 파일이 있는 폴더 = 프로젝트 기준


def resolve(path):
    """현재 위치가 어디든 찾아낸다. 작업 폴더 -> 스크립트 폴더 -> 스크립트/csv 순."""
    for cand in (path, os.path.join(BASE, path),
                 os.path.join(BASE, "csv", os.path.basename(path))):
        if os.path.exists(cand):
            return cand
    return path


def default_samples():
    """프로젝트 안의 라벨링 표본 파일을 찾는다."""
    out = []
    for name in ("labeling_sample_ko.csv", "labeling_sample_en.csv"):
        for d in (os.path.join(BASE, "csv"), BASE):
            p = os.path.join(d, name)
            if os.path.exists(p):
                out.append(p)
                break
    return out


def say(*parts):
    """어떤 콘솔에서도 죽지 않고 출력한다."""
    text = " ".join(str(p) for p in parts)
    try:
        print(text)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        print(text.encode(enc, "replace").decode(enc, "replace"))


# ---------------------------------------------------------------- 데이터 계층
class LabelStore:
    """CSV를 읽고 라벨을 쓴다. UI와 분리해 두어 따로 시험할 수 있다."""

    def __init__(self, path):
        self.path = path
        with open(path, encoding="utf-8-sig", newline="") as f:
            r = csv.DictReader(f)
            self.fields = list(r.fieldnames or [])
            self.rows = [dict(x) for x in r]
        if not self.rows:
            raise ValueError("빈 파일입니다: " + path)
        for col in ("label", "topic", "ai_label", "ai_conf", "audit"):
            if col not in self.fields:
                self.fields.append(col)
            for row in self.rows:
                if not row.get(col):
                    row[col] = ""
        self.undo_stack = []

        self.order = None          # 검수 모드일 때만 채워진다

    # --- AI 1차 라벨
    def ai(self, i):
        """(라벨문자열, 확신도) 또는 (None, None)"""
        r = self.rows[i]
        lab = str(r.get("ai_label", "")).strip()
        if not lab:
            return None, None
        try:
            conf = float(r.get("ai_conf") or 0.5)
        except ValueError:
            conf = 0.5
        return lab, conf

    def build_review_order(self, max_conf=None, audit_n=0, seed=2026):
        """검수 대상을 고른다.
        max_conf : 확신이 이 값 미만인 것만 (없으면 전부)
        audit_n  : 그 위에 무작위 N건을 더한다. 이 N건은 audit=1 로 표시해
                   나중에 편향 없는 정확도 추정에 쓴다."""
        import random
        pend = [i for i, r in enumerate(self.rows)
                if not str(r["label"]).strip() and str(r.get("ai_label", "")).strip()]
        conf = lambda i: (self.ai(i)[1] if self.ai(i)[1] is not None else 0.5)

        picked = [i for i in pend if max_conf is None or conf(i) < max_conf]
        if audit_n:
            rest = [i for i in pend if i not in set(picked)]
            random.Random(seed).shuffle(rest)
            extra = rest[:audit_n]
            for i in extra:
                self.rows[i]["audit"] = "1"
            picked += extra
            if extra:
                self.save()
        picked.sort(key=conf)
        self.order = picked
        return picked

    def agreement(self):
        """(검수 전체 일치율, 무작위 표본 일치율) — 표본 쪽이 편향 없는 추정치"""
        def rate(rs):
            if not rs:
                return None, 0
            ok = sum(1 for r in rs if r["label"] == r["ai_label"])
            return ok / len(rs), len(rs)
        both = [r for r in self.rows
                if str(r["label"]).strip() and str(r.get("ai_label", "")).strip()]
        aud = [r for r in both if str(r.get("audit", "")).strip() == "1"]
        return rate(both), rate(aud)

    # --- 조회
    def __len__(self):
        return len(self.rows)

    def get(self, i):
        return self.rows[i]

    def done_count(self):
        return sum(1 for r in self.rows if str(r["label"]).strip())

    def counts(self):
        c = {k: 0 for k in LABELS}
        c["?"] = 0
        for r in self.rows:
            v = str(r["label"]).strip()
            if v in c:
                c[v] += 1
        return c

    def first_unlabeled(self, start=0):
        if self.order is not None:                 # 검수 모드: 정해진 순서대로
            for i in self.order:
                if not str(self.rows[i]["label"]).strip():
                    return i
            return None
        n = len(self.rows)
        for off in range(n):
            i = (start + off) % n
            if not str(self.rows[i]["label"]).strip():
                return i
        return None

    # --- 변경
    def set_label(self, i, label, topic=""):
        before = (i, self.rows[i]["label"], self.rows[i]["topic"])
        self.undo_stack.append(before)
        self.rows[i]["label"] = label
        self.rows[i]["topic"] = topic
        self.save()

    def undo(self):
        if not self.undo_stack:
            return None
        i, label, topic = self.undo_stack.pop()
        self.rows[i]["label"] = label
        self.rows[i]["topic"] = topic
        self.save()
        return i

    # --- 저장 (임시 파일에 쓰고 바꿔치기 — 도중에 꺼져도 원본이 깨지지 않는다)
    def save(self):
        d = os.path.dirname(os.path.abspath(self.path)) or "."
        fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=self.fields)
                w.writeheader()
                w.writerows(self.rows)
            os.replace(tmp, self.path)
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise


# ---------------------------------------------------------------- 화면
def run_gui(path, topic_mode, review=False, max_conf=None, audit_n=0):
    import tkinter as tk
    from tkinter import font as tkfont

    store = LabelStore(path)
    if review:
        q = store.build_review_order(max_conf, audit_n)
        if not q:
            say("검수할 항목이 없습니다. 먼저 auto_label.py 를 돌리세요.")
            return
        say(f"검수 모드: {len(q)}건 (확신 낮은 것부터)")
    lang = (store.get(0).get("lang") or "").strip() or "?"

    root = tk.Tk()
    root.title(f"라벨링 — {os.path.basename(path)} [{lang}]")
    root.geometry("980x620")
    root.configure(bg="#1e1e1e")

    FG, BG, SUB = "#e8e8e8", "#1e1e1e", "#9aa0a6"
    f_big = tkfont.Font(family="Malgun Gothic", size=20)
    f_mid = tkfont.Font(family="Malgun Gothic", size=11)
    f_small = tkfont.Font(family="Malgun Gothic", size=10)

    state = {"i": store.first_unlabeled() or 0, "show_pol": False, "pending": None}

    head = tk.Label(root, bg=BG, fg=SUB, font=f_mid, anchor="w", justify="left")
    head.pack(fill="x", padx=16, pady=(12, 4))

    meta = tk.Label(root, bg=BG, fg=SUB, font=f_small, anchor="w")
    meta.pack(fill="x", padx=16)

    body = tk.Label(root, bg="#252526", fg=FG, font=f_big, wraplength=900,
                    justify="left", anchor="nw", padx=18, pady=18)
    body.pack(fill="both", expand=True, padx=16, pady=10)

    prompt = tk.Label(root, bg=BG, fg="#ffd479", font=f_mid, anchor="w")
    prompt.pack(fill="x", padx=16)

    keys = tk.Label(root, bg=BG, fg=SUB, font=f_small, anchor="w", justify="left",
                    text="0 부정   1 긍정   2 중립   3 관계없음   /  보류"
                         "        u 되돌리기   ← → 이동   Space 미작업으로   g 이동"
                         "   p 극성   Ctrl+S 저장   Esc 종료")
    keys.pack(fill="x", padx=16, pady=(0, 4))

    status = tk.Label(root, bg=BG, fg=SUB, font=f_small, anchor="w")
    status.pack(fill="x", padx=16, pady=(0, 12))

    def draw():
        i = state["i"]
        row = store.get(i)
        c = store.counts()
        done = store.done_count()
        head.config(text=f"{i+1} / {len(store)}   ·   작업 {done} "
                         f"({done/len(store)*100:.1f}%)   ·   "
                         f"부정 {c['0']}  긍정 {c['1']}  중립 {c['2']}  "
                         f"관계없음 {c['3']}  보류 {c['?']}")
        bits = [row.get("date", ""), row.get("source", "")]
        if state["show_pol"]:
            bits.append("극성 " + row.get("polarity", ""))
        cur = str(row.get("label", "")).strip()
        if cur:
            nm = LABELS.get(cur, cur)
            tp = row.get("topic", "")
            bits.append("현재 라벨 " + nm + (f" / {tp}" if tp else ""))
        alab, aconf = store.ai(i)
        if alab:
            bits.append(f"AI 제안 {LABELS.get(alab, alab)} (확신 {aconf:.2f})")
        meta.config(text="   ·   ".join(b for b in bits if b))
        body.config(text=row.get("sentence", ""))
        if state["pending"] is None and review:
            alab2, _ = store.ai(i)
            if alab2:
                prompt.config(text=f"Enter = AI 제안({LABELS.get(alab2, alab2)}) 수락"
                                   "     숫자 = 직접 지정")
            else:
                prompt.config(text="")
        elif state["pending"] is not None:
            prompt.config(text="주제를 고르세요 →  " +
                               "   ".join(f"{k} {v}" for k, v in TOPICS.items()) +
                               "    (Esc 건너뛰기)")
        else:
            prompt.config(text="")

    def move(delta):
        state["pending"] = None
        state["i"] = max(0, min(len(store) - 1, state["i"] + delta))
        draw()

    def go_next_unlabeled():
        state["pending"] = None
        nxt = store.first_unlabeled(state["i"] + 1)
        if nxt is None:
            status.config(text="남은 문장이 없습니다. 끝났습니다.")
        else:
            state["i"] = nxt
        draw()

    def commit(label, topic=""):
        i = state["i"]
        store.set_label(i, label, topic)
        state["pending"] = None
        status.config(text=f"{i+1}번 → {LABELS.get(label, label)}"
                           + (f" / {topic}" if topic else ""))
        nxt = store.first_unlabeled(i + 1)
        state["i"] = nxt if nxt is not None else min(i + 1, len(store) - 1)
        draw()

    def on_key(e):
        k = e.keysym
        ch = e.char

        if state["pending"] is not None:                 # 주제 선택 중
            if ch in TOPICS:
                commit(state["pending"], TOPICS[ch])
                return
            if k == "Escape":
                commit(state["pending"], "")
                return
            return

        if k in ("Return", "KP_Enter") and review:
            alab3, _ = store.ai(state["i"])
            if alab3:
                if alab3 == "0" and topic_mode:
                    state["pending"] = "0"; draw()
                else:
                    commit(alab3)
            return

        if ch in LABELS:
            if ch == "0" and topic_mode:
                state["pending"] = "0"
                draw()
            else:
                commit(ch)
        elif ch == "/":
            commit("?")
        elif ch in ("u", "U"):
            i = store.undo()
            if i is None:
                status.config(text="되돌릴 것이 없습니다.")
            else:
                state["i"] = i
                status.config(text=f"{i+1}번 되돌림")
            draw()
        elif k == "Left":
            move(-1)
        elif k == "Right":
            move(1)
        elif k == "space":
            go_next_unlabeled()
        elif ch in ("p", "P"):
            state["show_pol"] = not state["show_pol"]
            if state["show_pol"]:
                status.config(text="극성은 리뷰 전체의 추천/비추천입니다. "
                                   "문장의 정답이 아니니 보고 정하지 마세요.")
            draw()
        elif ch in ("g", "G"):
            ask_goto()
        elif k == "Escape":
            quit_app()

    def ask_goto():
        win = tk.Toplevel(root); win.title("이동"); win.configure(bg=BG)
        tk.Label(win, text="번호", bg=BG, fg=FG, font=f_mid).pack(padx=12, pady=6)
        ent = tk.Entry(win, font=f_mid); ent.pack(padx=12, pady=6); ent.focus_set()
        def ok(_=None):
            try:
                n = int(ent.get())
                state["i"] = max(0, min(len(store) - 1, n - 1))
                draw()
            except ValueError:
                pass
            win.destroy()
        ent.bind("<Return>", ok)
        tk.Button(win, text="이동", command=ok).pack(pady=8)

    def save_now(_=None):
        store.save()
        status.config(text="저장했습니다.")

    def quit_app(_=None):
        store.save()
        root.destroy()

    root.bind("<Key>", on_key)
    root.bind("<Control-s>", save_now)
    root.protocol("WM_DELETE_WINDOW", quit_app)
    draw()

    # PyCharm 뒤에 가려지지 않도록 앞으로 끌어낸다
    def to_front():
        root.deiconify()
        root.lift()
        root.attributes("-topmost", True)
        root.after(600, lambda: root.attributes("-topmost", False))
        root.focus_force()
    root.after(50, to_front)

    say("창이 열렸습니다. 보이지 않으면 Alt+Tab 으로 전환하세요.")
    root.mainloop()
    say("창을 닫았습니다. 저장 완료.")


# ---------------------------------------------------------------- 콘솔 대체 모드
def run_console(path, topic_mode, review=False, max_conf=None, audit_n=0):
    """tkinter 가 없거나 --console 을 준 경우. PyCharm 실행창에서 그대로 쓴다."""
    store = LabelStore(path)
    if review:
        q = store.build_review_order(max_conf, audit_n)
        if not q:
            say("검수할 항목이 없습니다. 먼저 auto_label.py 를 돌리세요."); return
        say(f"검수 모드: {len(q)}건 (확신 낮은 것부터)")
    i = store.first_unlabeled() or 0
    say(f"\n{os.path.basename(path)} — {len(store)}문장. "
          f"숫자 입력 후 엔터. u 되돌리기, n 다음, b 이전, q 종료\n")
    while True:
        row = store.get(i)
        c, done = store.counts(), store.done_count()
        say("-" * 70)
        say(f"{i+1}/{len(store)}  작업 {done} ({done/len(store)*100:.1f}%)  "
              f"부정{c['0']} 긍정{c['1']} 중립{c['2']} 관계없음{c['3']} 보류{c['?']}")
        say(f"[{row.get('date','')} · {row.get('source','')}]")
        say()
        say("  " + str(row.get("sentence", "")))
        say()
        cur = str(row.get("label", "")).strip()
        if cur:
            say(f"  (현재: {LABELS.get(cur, cur)}"
                  + (f" / {row.get('topic')}" if row.get("topic") else "") + ")")
        alab, aconf = store.ai(i)
        if alab:
            say(f"  AI 제안: {LABELS.get(alab, alab)} (확신 {aconf:.2f})")
        tail = "  [Enter=AI 수락]" if (review and alab) else ""
        ans = input("0 부정 / 1 긍정 / 2 중립 / 3 관계없음 / ? 보류" + tail + " > ").strip()
        if ans == "" and review and alab:
            ans = alab

        if ans in ("q", "Q"):
            store.save(); say("저장하고 종료합니다."); return
        if ans in ("u", "U"):
            j = store.undo()
            if j is None: say("되돌릴 것이 없습니다.")
            else: i = j
            continue
        if ans in ("n", "N") or (ans == "" and not review):
            i = min(i + 1, len(store) - 1); continue
        if ans in ("b", "B"):
            i = max(i - 1, 0); continue
        if ans in LABELS or ans == "?":
            topic = ""
            if ans == "0" and topic_mode:
                t = input("  주제  " + " ".join(f"{k}={v}" for k, v in TOPICS.items())
                          + " > ").strip()
                topic = TOPICS.get(t, "")
            store.set_label(i, ans, topic)
            nxt = store.first_unlabeled(i + 1)
            if nxt is None:
                say("\n남은 문장이 없습니다. 끝났습니다."); store.save(); return
            i = nxt
            continue
        say("  0 1 2 3 ? u n b q 중에 입력하세요.")


def check():
    """환경 진단. 안 될 때 이 출력을 그대로 보내면 원인을 알 수 있다."""
    import platform
    say("=" * 60)
    say("python     :", sys.version.replace("\n", " "))
    say("실행파일   :", sys.executable)
    say("os         :", platform.platform())
    say("작업폴더   :", os.getcwd())
    say("stdout 인코딩:", getattr(sys.stdout, "encoding", "?"))
    try:
        import tkinter
        say("tkinter    : 있음 (TkVersion", tkinter.TkVersion, ")")
        try:
            r = tkinter.Tk(); r.withdraw(); r.destroy()
            say("tkinter 창 : 생성 성공")
        except Exception as e:
            say("tkinter 창 : 생성 실패 ->", type(e).__name__, e)
    except Exception as e:
        say("tkinter    : 없음 ->", type(e).__name__, e)
    say("한글 출력  : 부정 긍정 중립 관계없음")
    for p in ("csv/labeling_sample_ko.csv", "csv/labeling_sample_en.csv",
              "labeling_sample_ko.csv", "labeling_sample_en.csv"):
        if os.path.exists(p):
            say("파일 있음  :", p, f"({os.path.getsize(p):,} bytes)")
    say("=" * 60)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    topic_mode = "--topic" in sys.argv
    force_console = "--console" in sys.argv

    if "--check" in sys.argv:
        check(); return
    have_tk = False
    if not force_console:
        try:
            import tkinter  # noqa: F401
            have_tk = True
        except ImportError:
            print("tkinter 가 없어 콘솔 모드로 실행합니다.")

    if args:
        path = resolve(args[0])
    else:
        found = default_samples()
        if len(found) == 1:
            path = found[0]
        elif found:
            say("\n어느 파일을 라벨링할까요?")
            for n, p in enumerate(found, 1):
                say(f"  {n}. {os.path.basename(p)}")
            sel = input("번호 > ").strip()
            path = found[int(sel) - 1] if sel.isdigit() and 1 <= int(sel) <= len(found) else found[0]
        elif have_tk:
            import tkinter as tk
            from tkinter import filedialog
            tk.Tk().withdraw()
            path = filedialog.askopenfilename(
                title="라벨링할 CSV 선택", initialdir=BASE,
                filetypes=[("CSV", "*.csv"), ("모든 파일", "*.*")])
        else:
            path = input("CSV 경로를 입력하세요 > ").strip().strip('"')

    if not path:
        say("파일을 고르지 않았습니다."); return
    if not os.path.exists(path):
        say("파일이 없습니다:", path)
        say("이 스크립트 기준 폴더:", BASE)
        say("찾은 표본 파일:", default_samples() or "없음")
        return
    say("열기:", path)

    review = "--review" in sys.argv or "--audit" in " ".join(sys.argv)
    def numopt(name, default=None):
        for a in sys.argv[1:]:
            if a.startswith("--" + name + "="):
                try:
                    return float(a.split("=", 1)[1])
                except ValueError:
                    return default
        return default
    max_conf = numopt("conf")
    audit_n = int(numopt("audit", 0) or 0)

    if "--stats" in sys.argv:
        st = LabelStore(path)
        (a_all, n_all), (a_aud, n_aud) = st.agreement()
        c = st.counts()
        say(f"\n파일: {path}")
        say(f"  확정 {st.done_count()} / {len(st)}")
        say(f"  분포  부정 {c['0']}  긍정 {c['1']}  중립 {c['2']}  관계없음 {c['3']}  보류 {c['?']}")
        if a_all is not None:
            say(f"  AI 일치율(검수 전체, 어려운 것 위주라 과소평가): {a_all*100:.1f}% ({n_all}건)")
        if a_aud is not None:
            say(f"  AI 일치율(무작위 표본, 보고서에 쓸 값): {a_aud*100:.1f}% ({n_aud}건)")
        else:
            say("  무작위 표본 검수가 아직 없습니다. --audit=200 으로 하세요.")
        return
    if have_tk:
        run_gui(path, topic_mode, review, max_conf, audit_n)
    else:
        run_console(path, topic_mode, review, max_conf, audit_n)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        say("\n[오류] 아래 내용을 그대로 복사해서 보내 주세요\n")
        traceback.print_exc()
        try:
            input("\n엔터를 누르면 닫힙니다 > ")
        except Exception:
            pass
