# -*- coding: utf-8 -*-
"""
에폭별 학습 손실과 검증 정확도 그래프.
csv/training_log.csv 를 읽는다. 컬럼: lang, epoch, loss, val_acc
코랩 학습 로그에 찍힌 숫자를 그대로 옮겨 적으면 된다.
출력: figs/fig7_training_curve.png
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

BASE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(BASE, "csv", "training_log.csv")
OUT = os.path.join(BASE, "figs", "fig7_training_curve.png")
os.makedirs(os.path.join(BASE, "figs"), exist_ok=True)

_names = {f.name for f in font_manager.fontManager.ttflist}
for cand in ["Malgun Gothic", "Noto Sans CJK KR", "NanumGothic",
             "AppleGothic", "Noto Sans CJK JP"]:
    if cand in _names:
        plt.rcParams["font.family"] = cand
        break
plt.rcParams["axes.unicode_minus"] = False

if not os.path.exists(LOG):
    raise SystemExit(f"{LOG} 가 없습니다. lang,epoch,loss,val_acc 컬럼으로 만들어 주세요.")

df = pd.read_csv(LOG, encoding="utf-8-sig")
need = {"lang", "epoch", "loss", "val_acc"}
missing = need - set(df.columns)
if missing:
    raise SystemExit(f"컬럼이 모자랍니다: {missing}")

NAME = {"ko": "KoELECTRA (한국어)", "en": "DeBERTa-v3 (영어)"}
COLOR = {"ko": "#d4553f", "en": "#3f7fd4"}

fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))

for lang, g in df.groupby("lang"):
    g = g.sort_values("epoch")
    c = COLOR.get(lang, "#8a8f98")
    ax[0].plot(g["epoch"], g["loss"], "o-", color=c, label=NAME.get(lang, lang))
    ax[1].plot(g["epoch"], g["val_acc"], "o-", color=c, label=NAME.get(lang, lang))
    for x, y in zip(g["epoch"], g["val_acc"]):
        ax[1].annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                       xytext=(0, 7), ha="center", fontsize=9, color=c)

ax[0].set_title("에폭별 학습 손실", fontweight="bold")
ax[0].set_xlabel("에폭"); ax[0].set_ylabel("평균 손실")
ax[1].set_title("에폭별 검증 정확도", fontweight="bold")
ax[1].set_xlabel("에폭"); ax[1].set_ylabel("정확도")
ax[1].margins(y=.18)   # 값 라벨이 위쪽에서 잘리지 않도록

for a in ax:
    a.set_xticks(sorted(df["epoch"].unique()))
    a.grid(alpha=.3)
    a.legend()

plt.tight_layout()
plt.savefig(OUT, dpi=150)
print("->", OUT)
print(df.to_string(index=False))
