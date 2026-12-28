"""시스템 구조도 (논문 그림, 전체 폭 160 mm, 그림 안 글자 영문, 제목 없음)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Patch
from matplotlib.lines import Line2D

F = Path(__file__).resolve().parents[1] / "figures"
import os
OUT = Path(os.environ.get("FIG_OUT", F))
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "svg.fonttype": "none"})

W, H = 6.3, 3.04
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

# 그룹 색(흑백에서도 명도 차이): 표정 클라이언트 / 서버 / 브라우저
C_FACE, C_SRV, C_WEB = "#cddbea", "#f6efe3", "#b9d9c3"
EDGE = "#333333"
FS, FS_S = 7.5, 7


def box(cx, cy, w, h, text, fc, ls="-", fs=FS, bold_first=False, lw=0.7):
    p = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                       fc=fc, ec=EDGE, lw=lw, ls=ls)
    ax.add_patch(p)
    if bold_first:
        first, rest = text.split("\n", 1)
        ax.text(cx, cy + h / 2 - 0.05, first, ha="center", va="top", fontsize=fs, fontweight="bold")
        ax.text(cx, cy - 0.06, rest, ha="center", va="center", fontsize=fs, linespacing=1.15)
    else:
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, linespacing=1.15)
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def arrow(x0, y0, x1, y1, cs="arc3", lw=1.1, color=EDGE):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", lw=lw, color=color,
                                shrinkA=0, shrinkB=0, connectionstyle=cs))


def label(x, y, t, ha="center", va="center", fs=FS_S, style="italic", bg=True):
    ax.text(x, y, t, ha=ha, va=va, fontsize=fs, style=style, linespacing=1.1, color="#222222",
            bbox=dict(fc="white", ec="none", pad=0.6) if bg else None)


Y1, Y2, Y3 = 2.28, 1.64, 0.78        # 윗줄(표정), 가운데(문장 태그), 편집기
YA, YB = 1.06, 0.5                   # 음성화 두 갈래: A 편집기 미리 듣기, B 최종 음성
h1 = 0.44
# ── 윗줄: 표정 인식 클라이언트
b1 = box(1.42, Y1, 0.62, h1, "Webcam", C_FACE)
b2 = box(2.27, Y1, 0.8, h1, "MediaPipe\nface detection", C_FACE)
b3 = box(3.2, Y1, 0.86, h1, "CNN (FER2013)\nor HSEmotion", C_FACE)
b4 = box(4.18, Y1, 0.86, h1, "Stabilization\n(display only)", C_FACE)
for a, b in [(b1, b2), (b2, b3), (b3, b4)]:
    arrow(a[2], Y1, b[0], Y1)
# ── 오른쪽 열: 서버 → 편집기
XR, WR = 5.62, 0.98
b5 = box(XR, Y1, WR, h1, "Event buffer", C_SRV)
arrow(b4[2], Y1, b5[0], Y1)
# 원시 확률 요약은 안정화를 거치지 않고 서버로 간다(문장 태깅용)
yb = Y1 + h1 / 2 + 0.14
xs, xe = (b3[0] + b3[2]) / 2, b5[0] + 0.25
ax.plot([xs, xs, xe], [Y1 + h1 / 2, yb, yb], color=EDGE, lw=1.1, solid_capstyle="butt")
arrow(xe, yb, xe, Y1 + h1 / 2)
label((xs + xe) / 2, yb, "frame probabilities (not stabilized) for tagging", fs=FS_S)
b6 = box(XR, Y2, WR, 0.4, "Sentence tag\n(probability mass)", C_SRV)
arrow(XR, b5[1], XR, b6[3])
label(XR - WR / 2 - 0.05, (b5[1] + b6[3]) / 2, "sentence span at . ! ?", ha="right", fs=FS_S)
b7 = box(XR, Y3, WR, 0.6, "Web editor\n<Happy> tag\n(editable)", C_WEB, bold_first=True)
arrow(XR, b6[1], XR, b7[3])

# ── 음성화 두 갈래 (오른쪽 → 왼쪽)
hl = 0.34
XS, WS = 4.12, 1.24      # 1단계 합성
XP, WP = 2.78, 1.05    # 2단계 운율 처리
XO, WO = 1.46, 0.74    # 출력
# 편집기 → 문장별로 두 갈래
xj = b7[0] - 0.16
ax.plot([b7[0], xj], [Y3, Y3], color=EDGE, lw=1.1)
ax.plot([xj, xj], [YB, YA], color=EDGE, lw=1.1)
label(xj - 0.06, YA + hl / 2 + 0.07, "per sentence", ha="center", fs=6.3, bg=False)
# A: 편집기 미리 듣기(실시간, 온라인 TTS)
a1 = box(XS, YA, WS, hl, "1 Synthesis\nedge-tts + SSML", "white", ls=(0, (3, 1.5)), fs=7)
a2 = box(XP, YA, WP, hl, "2 Prosody (PSOLA)\nk = 0–1", C_SRV, fs=7)
a3 = box(XO, YA, WO, hl, "Merged\naudio", C_SRV, fs=7)
arrow(xj, YA, a1[2], YA); arrow(a1[0], YA, a2[2], YA); arrow(a2[0], YA, a3[2], YA)
ax.text(0.92, YA + hl / 2 + 0.05, "A  Editor preview (real time)", ha="left", va="bottom", fontsize=6.8,
        fontweight="bold")
# B: 최종 음성(오프라인, 청취 평가)
c1 = box(XS, YB, WS, hl, "1 Synthesis\nQwen3-TTS + instruction", "white", ls=(0, (1, 1.2)), fs=7)
c2 = box(XP, YB, WP, hl, "2 Prosody (PSOLA)\nweak, sad & angry only", C_SRV, fs=7)
c3 = box(XO, YB, WO, hl, "Final audio\n(listening test)", C_SRV, fs=7)
arrow(xj, YB, c1[2], YB); arrow(c1[0], YB, c2[2], YB); arrow(c2[0], YB, c3[2], YB)
ax.text(0.92, YB + hl / 2 + 0.05, "B  Final voice (offline)", ha="left", va="bottom", fontsize=6.8,
        fontweight="bold")
b11 = a3

# ── 창작자 (루프)
cx, cy = 0.42, 1.7
ax.add_patch(Circle((cx, cy + 0.22), 0.085, fc="#666666", ec="none"))
ax.add_patch(FancyBboxPatch((cx - 0.15, cy - 0.1), 0.3, 0.2, boxstyle="round,pad=0,rounding_size=0.09",
                            fc="#666666", ec="none"))
ax.text(cx, cy - 0.17, "Creator", ha="center", va="top", fontsize=8, fontweight="bold")
arrow(cx, cy + 0.36, b1[0], Y1, cs="angle,angleA=90,angleB=180,rad=0")
label(cx + 0.03, Y1 + 0.15, "makes\nexpressions", ha="left", fs=FS_S, bg=False)
arrow(b11[0], YA, cx, cy - 0.36, cs="angle,angleA=180,angleB=-90,rad=0")
label(cx + 0.03, YA - 0.12, "listens", ha="left", fs=FS_S, bg=False)
# 대본 작성·태그 수정 → 편집기 (아래 레일)
yr = 0.1
ax.plot([cx - 0.24, cx - 0.24, XR], [cy - 0.05, yr, yr], color=EDGE, lw=1.1, solid_capstyle="butt")
ax.plot([cx - 0.24, cx - 0.06], [cy - 0.05, cy - 0.05], color=EDGE, lw=1.1)
arrow(XR, yr, XR, b7[1])
label(3.0, yr, "writes the script, edits tags, adjusts intensity k", fs=FS_S)

# ── 세 단계 묶음(회색 점선): 1 표정 인식 / 2 문장 태깅·수정 / 3 음성화
def group(x0, y0, x1, y1, label, lx, ly, ha="left"):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.08",
                                fc="#f4f4f4", ec="#8a8a8a", lw=0.8, ls=(0, (4, 2)), zorder=0))
    ax.text(lx, ly, label, ha=ha, va="bottom", fontsize=6.8, fontweight="bold", color="#555555", zorder=1)
group(1.0, 1.96, 4.72, 2.73, "Stage 1  Expression recognition", 1.02, 2.75)
group(5.08, 0.2, 6.2, 2.73, "Stage 2  Tagging & editing", 6.2, 2.75, ha="right")
group(0.84, 0.2, 5.0, 1.5, "Stage 3  Voicing", 0.86, 1.52)

# ── 범례
items = [Patch(fc=C_FACE, ec=EDGE, lw=0.7, label="Face client (local)"),
         Patch(fc=C_SRV, ec=EDGE, lw=0.7, label="Server (local)"),
         Patch(fc=C_WEB, ec=EDGE, lw=0.7, label="Web editor (browser)"),
         Patch(fc="white", ec=EDGE, lw=0.7, ls=(0, (3, 1.5)), label="Online TTS"),
         Patch(fc="white", ec=EDGE, lw=0.7, ls=(0, (1, 1.2)), label="Synthesized offline (listening test)")]
ax.legend(handles=items, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=5, frameon=False,
          fontsize=FS_S - 0.5, handlelength=1.3, handleheight=0.9, columnspacing=0.9, borderaxespad=0)

for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"fig_architecture.{ext}", dpi=300)
print("saved")
