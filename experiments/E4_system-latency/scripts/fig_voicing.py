"""음성화 방식 = 1단계 합성 × 2단계 운율 처리 (논문 그림, 한 단 폭, 그림 안 글자 영문, 제목 없음)."""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

F = Path(__file__).resolve().parents[1] / "figures"
OUT = Path(os.environ.get("FIG_OUT", F))
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "svg.fonttype": "none"})

W, H = 3.3, 1.95
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

EDGE = "#333333"
C_SYN, C_PRO, C_NONE = "#f6efe3", "#cddbea", "white"
FS = 6.6

# 열: 방식 이름 | 1단계 | 2단계 | 쓰인 곳
X_NAME, X1, X2, X_USE = 0.04, 1.12, 2.02, 2.56
BW1, BW2, BH = 0.72, 0.72, 0.3


def box(cx, cy, w, h, text, fc, ls="-", tc="black", ec=EDGE):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle="round,pad=0,rounding_size=0.04", fc=fc, ec=ec, lw=0.6, ls=ls))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=FS, linespacing=1.1, color=tc)


def arrow(x0, x1, y, color=EDGE):
    ax.annotate("", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="-|>,head_length=0.3,head_width=0.15", lw=0.8, color=color,
                                shrinkA=0, shrinkB=0))


# 머리줄
YH = H - 0.13
ax.text(X_NAME, YH, "Method", ha="left", va="center", fontsize=FS, fontweight="bold")
ax.text(X1, YH, "Step 1\nSynthesis", ha="center", va="center", fontsize=FS, fontweight="bold", linespacing=1.05)
ax.text(X2, YH, "Step 2\nProsody (PSOLA)", ha="center", va="center", fontsize=FS, fontweight="bold",
        linespacing=1.05)
ax.text(X_USE, YH, "Role in STAGE", ha="left", va="center", fontsize=FS, fontweight="bold")
ax.plot([0.03, W - 0.03], [H - 0.29, H - 0.29], color=EDGE, lw=0.6)

rows = [
    ("SSML+PSOLA", "SSML\n(edge-tts)", ("Full\n(k = 0–1)", C_PRO, "-"), "Editor preview\n(fast)", False, True),
    ("Timbre-\npreserving", "Neutral", ("Full\n(k = 0–1)", C_PRO, "-"), "Comparison\nonly", True, False),
    ("Instruction\nvoice", "Instruction\n(Qwen3-TTS)", ("None", C_NONE, (0, (2, 1.5))), "Comparison\nonly", True, False),
    ("Final voice", "Instruction\n(Qwen3-TTS)", ("Weak: sad 0.2,\nangry 0.4", C_PRO, "-"), "Final voice\n(offline)", False, True),
]
GRAY = "#9a9a9a"
y0, dy = H - 0.55, 0.4
for i, (name, s1, (s2, c2, ls2), use, dim, bold) in enumerate(rows):
    y = y0 - i * dy
    tc = GRAY if dim else "black"
    ax.text(X_NAME, y, name, ha="left", va="center", fontsize=FS, linespacing=1.05, color=tc,
            fontweight="bold" if bold else "normal")
    box(X1, y, BW1, BH, s1, "#fbf8f2" if dim else C_SYN, tc=tc, ec=GRAY if dim else EDGE)
    arrow(X1 + BW1 / 2, X2 - BW2 / 2, y, color=GRAY if dim else EDGE)
    box(X2, y, BW2, BH, s2, ("#e8eef5" if c2 == C_PRO else c2) if dim else c2, ls=ls2, tc=tc,
        ec=GRAY if dim else EDGE)
    arrow(X2 + BW2 / 2, X_USE - 0.04, y, color=GRAY if dim else EDGE)
    ax.text(X_USE, y, use, ha="left", va="center", fontsize=FS, linespacing=1.05, color=tc,
            fontweight="bold" if bold else "normal")

for ext in ("pdf", "png", "svg"):
    fig.savefig(OUT / f"fig_voicing.{ext}", dpi=300)
print("saved")
