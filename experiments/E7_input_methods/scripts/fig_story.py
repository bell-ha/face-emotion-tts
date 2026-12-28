"""원고 결과 그림 3개(2026-12-24 v12 재구성): 영문만, 제목 없음, 흑백, 76 mm 단 폭, 300 dpi.
  fig_why_face        같은 대사를 여섯 감정으로 연기한 예(배우 5, 'Dogs are sitting by the door.'):
                      글 기반 추정 vs 표정 태그(HSEmotion, 확률 질량) + 평가 배우 20명 1,040클립 전체 정답률
  fig_listen_confusion 청취 평가 1부 혼동 행렬(청취자 3명 × 24문항, 감정마다 12응답)
  fig_chain           표정 → 태그 → 청취자 사슬: 단계별 전달률과 기준선
실행: .venv/bin/python experiments/E7_input_methods/scripts/fig_story.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
FIG = ROOT / "experiments" / "E7_input_methods" / "figures"
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.linewidth": 0.6, "savefig.dpi": 300})
COL = 76 / 25.4
E = ["happy", "sad", "angry", "surprise", "fear", "neutral"]
EN = {"happy": "Happy", "sad": "Sad", "angry": "Angry", "surprise": "Surprise", "fear": "Fear", "neutral": "Neutral"}
KO = {"행복": "happy", "슬픔": "sad", "분노": "angry", "놀람": "surprise", "두려움": "fear", "중립": "neutral"}
RAV = {"Happy": "happy", "Sad": "sad", "Angry": "angry", "Surprise": "surprise", "Fear": "fear", "Neutral": "neutral"}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def why_face():
    d = pd.read_csv(ROOT / "experiments/E5_improvements/results/test_per_clip_mtl.csv")
    p = d["clip"].str.split("-")
    x = d[(d.actor == 11) & (p.str[4] == "01") & (p.str[5] == "01") & ((p.str[3] == "02") | (d.emotion == "Neutral"))
          & d.emotion.isin(RAV)]
    rows = [(RAV[r.emotion], KO.get(r.tag_T2_mass_tuned, "neutral")) for r in x.itertuples()]
    rows.sort(key=lambda r: E.index(r[0]))
    text = json.loads((ROOT / "experiments/E7_input_methods/results/text_guesses.json").read_text())["Kids are talking by the door."]
    s = pd.read_csv(ROOT / "experiments/E7_input_methods/results/summary.csv")
    acc = {m: float(s[s.method.str.contains(k)].acc.iloc[0]) for m, k in
           [("text", "글 기반"), ("major", "최다"), ("cnn", "CNN"), ("hse", "HSEmotion")]}
    fig = plt.figure(figsize=(COL, 2.55))
    ax = fig.add_axes([0.0, 0.42, 1.0, 0.58]); ax.axis("off"); ax.set_xlim(0, 3); ax.set_ylim(-0.6, len(rows) + 1.25)
    ax.text(0.05, len(rows) + 0.95, "(a) Same line, six acted emotions (actor 11)", fontsize=7, va="center")
    ax.text(0.05, len(rows) + 0.35, '"Kids are talking by the door."', fontsize=6.5, style="italic", va="center")
    for j, h in enumerate(["Acted emotion", "Text-based estimate", "Face tag (STAGE)"]):
        ax.text(0.5 + j, len(rows) - 0.45, h, ha="center", fontsize=6.5, fontweight="bold")
    for i, (emo, tag) in enumerate(rows):
        y = len(rows) - 1.15 - i
        ax.text(0.5, y, EN[emo], ha="center", va="center")
        for j, pred in ((1, text), (2, tag)):
            ok = pred == emo
            ax.text(1.5 + (j - 1) - 0.08, y, EN[pred], ha="right", va="center", color="black" if ok else "0.45")
            ax.text(1.5 + (j - 1), y, "✓" if ok else "✗", ha="left", va="center", fontfamily="DejaVu Sans",
                    color="black" if ok else "0.45")
    ax.plot([0.05, 2.95], [len(rows) - 0.75] * 2, color="black", lw=0.5)
    ax2 = fig.add_axes([0.36, 0.07, 0.6, 0.27])
    labs = ["Text-based\nestimate", "Face tag\n(CNN)", "Face tag\n(HSEmotion)"]
    vals = [acc["text"], acc["cnn"], acc["hse"]]
    b = ax2.barh(range(3)[::-1], [v * 100 for v in vals], color=["white", "0.55", "0.3"], edgecolor="black", lw=0.6, height=0.62)
    for yy, v in zip(range(3)[::-1], vals):
        ax2.text(v * 100 + 1.5, yy, f"{v * 100 + 1e-6:.1f}%", va="center", fontsize=6.5)
    ax2.axvline(acc["major"] * 100, color="black", ls=":", lw=0.7)
    ax2.text(acc["major"] * 100 + 1, 2.55, f"text-only ceiling {acc['major'] * 100:.1f}%", fontsize=5.5, va="center")
    ax2.set_yticks(range(3)[::-1]); ax2.set_yticklabels(labs, fontsize=6)
    ax2.set_xlim(0, 80); ax2.set_xlabel("Tag accuracy, 1,040 clips of 20 actors (%)", fontsize=6.5)
    ax2.spines[["top", "right"]].set_visible(False)
    fig.text(0.02, 0.37, "(b) All test clips", fontsize=7)
    save(fig, "fig_why_face")


def confusion():
    t = pd.read_csv(ROOT / "data/listening_final/results/trials_b1.csv")
    t = t[(t.kind == "test") & (t.excluded == 0)]
    M = np.array([[((t.target == a) & (t.resp == b)).sum() for b in E] for a in E], float)
    P = M / M.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(COL, 2.45))
    ax.imshow(P, cmap="Greys", vmin=0, vmax=1)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{int(M[i, j])}", ha="center", va="center", fontsize=6.5,
                    color="white" if P[i, j] > 0.5 else "black")
    ax.set_xticks(range(6)); ax.set_xticklabels([EN[e] for e in E], rotation=40, ha="right", fontsize=6.5)
    ax.set_yticks(range(6)); ax.set_yticklabels([f"{EN[e]} ({100 * M[i, i] / M[i].sum():.0f}%)" for i, e in enumerate(E)], fontsize=6.5)
    ax.set_xlabel("Listener response", fontsize=7); ax.set_ylabel("Emotion of the final voice", fontsize=7)
    save(fig, "fig_listen_confusion")


def chain():
    s = json.loads((ROOT / "data/listening_final/results/summary_final.json").read_text())
    e5 = json.loads((ROOT / "experiments/E5_improvements/results/e5_summary.json").read_text())
    hse = e5["hse_dev_selection"]["chosen"]
    tag = {c: e5[k]["test"]["tagging"]["T2_mass_tuned"]["tag_acc_ci"][0] for c, k in (("CNN", "cnn"), ("HSEmotion", hse))}
    base = {c: e5[k]["test"]["tagging"]["B0_thesis(0.5,0.4)"]["tag_acc_ci"][0] for c, k in (("CNN", "cnn"), ("HSEmotion", hse))}
    fv = s["face_to_voice"]
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    groups = [("Face → tag", [tag["CNN"], tag["HSEmotion"]], [("baseline rule", base["CNN"], base["HSEmotion"])]),
              ("Final voice →\nlistener", [s["acc"]["acc"]], [("random choice", 1 / 6)]),
              ("Face → listener\n(computed)", [fv["CNN"]["face"], fv["HSEmotion"]["face"]],
               [("random tags", 0.1624), ("all tags correct", fv["HSEmotion"]["ceiling"])])]   # 무작위 태그 하한: transfer_reanalysis.py
    y = 0; yt = []; ylab = []
    for gname, vals, refs in groups:
        n = len(vals)
        ys = [y - k * 0.42 for k in range(n)]
        cols = ["0.55", "0.3"] if n == 2 else ["0.4"]
        for yy, v, c in zip(ys, vals, cols):
            ax.barh(yy, v * 100, height=0.36, color=c, edgecolor="black", lw=0.6)
            ax.text(v * 100 + 1, yy, f"{v * 100 + 1e-6:.1f}%", va="center", fontsize=6.5)
        for r in refs:
            if len(r) == 3:   # 분류기별 기준선
                for yy, v in zip(ys, r[1:]):
                    ax.plot([v * 100] * 2, [yy - 0.2, yy + 0.2], color="black", lw=1.1)
                ax.text(r[1] * 100, ys[0] + 0.3, r[0], fontsize=5.5, ha="center")
            else:
                ax.plot([r[1] * 100] * 2, [ys[0] + 0.25, ys[-1] - 0.25], color="black", ls=":", lw=0.8)
                ax.text(r[1] * 100, ys[0] + 0.33, r[0], fontsize=5.5, ha="center")
        yt.append(np.mean(ys)); ylab.append(gname)
        y = ys[-1] - 0.95
    ax.set_yticks(yt); ax.set_yticklabels(ylab, fontsize=6.5)
    ax.set_xlim(0, 80); ax.set_xlabel("Intended emotion recognized (%)", fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc="0.55", ec="black", lw=0.6, label="CNN tags"), Patch(fc="0.3", ec="black", lw=0.6, label="HSEmotion tags")],
              loc="lower right", fontsize=6, frameon=False)
    save(fig, "fig_chain")


if __name__ == "__main__":
    why_face(); confusion(); chain(); print("saved")
