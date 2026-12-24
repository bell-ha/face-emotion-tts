"""E6 청취 평가 자극 만들기: E3e(대사형 새 문장) run1 음성을 청취 평가용 mp3와 목록으로 바꾼다.

블록 1 (감정 판별, 주 근거): 평가 문장 8개 × 6감정 = 48칸. 조건 4개(OI, ODP100, DP, D)를 라틴 방격 목록 4개로 배정한다.
  목록 L에서 문장 i, 감정 e 칸의 조건 = CONDS[(i + e + L) % 4]
  → 한 사람은 48문항(조건마다 12개, 조건×감정마다 2개)을 듣고, 같은 문장·감정을 두 번 듣지 않는다.
블록 2 (짝 비교, 보조): 같은 목소리의 두 음성을 연달아 듣고 고른다. 중립은 뺀다(5감정 × 2문장).
  P1: OI 대 ODP100   (같은 OpenAI 목소리에서 지시문 대 STAGE 운율)
  P2: ODP100 대 ODP050 (감정 강도 k = 1 대 0.5)
  감정 e의 두 문장 = 평가 문장 목록에서 (2e, 2e+1) 번째(8개를 고르게 돌려 씀)
기타: 연습 2문항(P01, P02; 평가 문장 아님), 볼륨 맞춤용 중립 1개, 주의 확인 2개(edge-tts 중립 목소리로 지시),
      이어폰 확인용 역위상 3음 검사 6세트(Woods et al., 2017 방식).

음량: (문장 × 조건)마다 그 조건의 중립 음성의 활성 구간 RMS를 −20 dBFS로 맞추는 이득 하나를 모든 감정에 적용
      (감정 간 음량 차이는 STAGE 운율의 일부이므로 유지). 그 뒤 모든 자극에 공통 배율을 곱해 샘플 피크 ≤ −2 dBFS.
무음: 피크 대비 −40 dB 기준으로 앞뒤를 자르고, 앞 300 ms(블루투스 재생 시작 잘림 대비)·뒤 150 ms, 10 ms 페이드.
파일 이름은 무작위 번호(s001…)이며, 정답과 조건은 key.json에만 둔다(페이지에는 넣지 않음).

출력: data/listening_main/ (git 제외)
  a/*.mp3, hp/*.wav, cal.mp3, key.json(번호 → 조건·문장·감정; 비공개), design.json(페이지가 읽는 목록, 정답 없음)
실행: .venv/bin/python experiments/E6_listening/scripts/build_stimuli.py
"""
from __future__ import annotations

import asyncio
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[3]
E3 = ROOT / "experiments" / "E3_emotional-speech"
sys.path.insert(0, str(E3 / "scripts"))
import common as C  # noqa: E402

_EDGE = ROOT / "data" / "pylib_edge_tts_7.3.1"
if _EDGE.exists():
    sys.path.insert(0, str(_EDGE))
sys.path.insert(0, str(ROOT / "app" / "tts"))
import prosody as P  # noqa: E402

SRC = ROOT / "data" / "E3e_audio" / "run1"
OUT = ROOT / "data" / "listening_main"
SENT = json.loads((E3 / "E3e_dialogue" / "results" / "sentences.json").read_text())
TEST = sorted(k for k in SENT if k.startswith("T"))
PRAC = sorted(k for k in SENT if k.startswith("P"))
EMOS = C.EMOS                       # happy, sad, angry, surprise, fear, neutral
CONDS = ["OI", "ODP100", "DP", "D"]
NEUTRAL_OF = {"OI": "OI", "ODP100": "ODP100", "ODP050": "ODP050", "DP": "DP", "D": "D", "ON": "ON", "B": "B"}
PRE, POST, PEAK = 0.30, 0.15, 10 ** (-2 / 20)
ATTN = {"sad": "이 문항에서는 슬픔을 골라 주세요.", "surprise": "이 문항에서는 놀람을 골라 주세요."}
rng = random.Random(20261223)


def read(path):
    y, sr = sf.read(path)
    return (y.mean(1) if y.ndim > 1 else y), sr


def trim(y, sr):
    fr = int(0.01 * sr)
    e = np.array([np.sqrt(np.mean(y[i * fr:(i + 1) * fr] ** 2)) for i in range(len(y) // fr)])
    act = np.where(e > e.max() * 10 ** (-40 / 20))[0]
    z = y[act[0] * fr:(act[-1] + 1) * fr].copy()
    f = int(0.01 * sr)
    w = np.linspace(0, 1, f)
    z[:f] *= w
    z[-f:] *= w[::-1]
    return np.concatenate([np.zeros(int(PRE * sr)), z, np.zeros(int(POST * sr))])


def active_db(y, sr):
    fr = int(0.01 * sr)
    e = np.array([np.mean(y[i * fr:(i + 1) * fr] ** 2) for i in range(len(y) // fr)])
    return 10 * np.log10(np.mean(e[e > e.max() * 1e-4]))


def src_path(cond, sid, emo):
    return SRC / cond / f"{sid}_{emo}.wav"


async def edge_say(text, path):
    mp3 = await P._edge_async(text, P.C_PRESETS["neutral"]["rate"], P.C_PRESETS["neutral"]["pitch"],
                              P.C_PRESETS["neutral"]["volume"], P.VOICE)
    sf.write(path, P.mp3_to_array(mp3), P.SR, subtype="PCM_16")


def headphone_sets(sr=24000):
    """역위상 3음 검사: 200 Hz 1초 음 3개 중 하나는 −6 dB(정답), 하나는 좌우 역위상(스피커로 들으면 작게 들림)."""
    t = np.arange(int(1.0 * sr)) / sr
    ramp = np.minimum(1, np.minimum(t, t[::-1]) / 0.1)
    tone = 0.25 * np.sin(2 * np.pi * 200 * t) * ramp
    gap = np.zeros((int(0.5 * sr), 2))
    sets = []
    for k in range(6):
        order = [0, 1, 2]
        rng.shuffle(order)                     # order[j]: 0 = 보통, 1 = −6 dB(정답), 2 = 역위상
        parts = []
        for j, kind in enumerate(order):
            if kind == 0:
                s = np.stack([tone, tone], 1)
            elif kind == 1:
                s = np.stack([tone, tone], 1) * 10 ** (-6 / 20)
            else:
                s = np.stack([tone, -tone], 1)
            parts += [s, gap] if j < 2 else [s]
        sets.append((np.concatenate(parts), order.index(1) + 1))
    return sets


def main():
    (OUT / "a").mkdir(parents=True, exist_ok=True)
    (OUT / "hp").mkdir(exist_ok=True)
    tmp = OUT / "_tmp"
    tmp.mkdir(exist_ok=True)
    # 주의 확인 음성(edge-tts 중립)
    for emo, text in ATTN.items():
        f = tmp / f"attn_{emo}.wav"
        if not f.exists():
            asyncio.run(edge_say(text, f))

    items = []   # (kind, cond, sid, emo, src)
    for sid in TEST:
        for emo in EMOS:
            for cond in CONDS:
                items.append(("test", cond, sid, emo, src_path(cond, sid, emo)))
            items.append(("test", "ODP050", sid, emo, src_path("ODP050", sid, emo)))
    prac = [("practice", "OI", PRAC[0], "happy", src_path("OI", PRAC[0], "happy")),
            ("practice", "D", PRAC[1], "sad", src_path("D", PRAC[1], "sad"))]
    attn = [("attention", "ATTN", "-", emo, tmp / f"attn_{emo}.wav") for emo in ATTN]
    cal = ("cal", "ON", PRAC[0], "neutral", src_path("ON", PRAC[0], "neutral"))
    allx = items + prac + attn + [cal]

    clips = {}
    for it in allx:
        y, sr = read(it[4])
        clips[it] = (trim(y, sr), sr)
    # (문장 × 조건)마다 그 조건 중립 기준 이득
    gain = {}
    for it in allx:
        kind, cond, sid, emo, _ = it
        if kind in ("test", "practice", "cal"):
            key = (sid, cond)
            if key not in gain:
                ref = src_path(NEUTRAL_OF[cond], sid, "neutral")
                y, sr = read(ref)
                gain[key] = -20 - active_db(trim(y, sr), sr)
    scaled = {}
    for it, (y, sr) in clips.items():
        kind, cond, sid, emo, _ = it
        g = gain[(sid, cond)] if kind in ("test", "practice", "cal") else -20 - active_db(y, sr)
        scaled[it] = (y * 10 ** (g / 20), sr)
    scale = min(1.0, PEAK / max(np.abs(y).max() for y, _ in scaled.values()))
    print(f"common peak scale {scale:.3f} → neutral level {-20 + 20 * np.log10(scale):.1f} dBFS")

    ids = list(range(1, len(items) + 1))
    rng.shuffle(ids)
    key, name_of = {}, {}
    for it, n in zip(items, ids):
        name_of[it] = f"s{n:03d}"
    for it in prac:
        name_of[it] = f"p{prac.index(it) + 1}"
    for it in attn:
        name_of[it] = f"x{attn.index(it) + 1}"
    name_of[cal] = "cal"
    for it, (y, sr) in scaled.items():
        name = name_of[it]
        dst = OUT / ("cal.mp3" if name == "cal" else f"a/{name}.mp3")
        wav = tmp / "w.wav"
        sf.write(wav, y * scale, sr, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-ac", "1", "-ar", "24000", "-b:a", "64k", str(dst)],
                       check=True)
        kind, cond, sid, emo, _ = it
        key[name] = dict(kind=kind, cond=cond, sid=sid, emotion=emo,
                         level_db=round(active_db(y * scale, sr), 2), dur_s=round(len(y) / sr, 2))

    # 블록 1 목록 (라틴 방격)
    lists = []
    for L in range(4):
        cells = []
        for i, sid in enumerate(TEST):
            for e, emo in enumerate(EMOS):
                cond = CONDS[(i + e + L) % 4]
                cells.append(name_of[("test", cond, sid, emo, src_path(cond, sid, emo))])
        lists.append(cells)
        # 균형 확인: 조건마다 12개, 조건×감정마다 2개
        for c in CONDS:
            assert sum(key[n]["cond"] == c for n in cells) == 12
            for emo in EMOS:
                assert sum(key[n]["cond"] == c and key[n]["emotion"] == emo for n in cells) == 2
    # 블록 2 짝
    pairs = []
    for e, emo in enumerate(EMOS[:5]):
        for sid in (TEST[(2 * e) % 8], TEST[(2 * e + 1) % 8]):
            for a, b, tag in (("OI", "ODP100", "P1"), ("ODP100", "ODP050", "P2")):
                pairs.append(dict(tag=tag, emo=emo, a=name_of[("test", a, sid, emo, src_path(a, sid, emo))],
                                  b=name_of[("test", b, sid, emo, src_path(b, sid, emo))]))
    # 이어폰 검사
    hp_ans = []
    for k, (y, ans) in enumerate(headphone_sets()):
        sf.write(OUT / "hp" / f"h{k + 1}.wav", y, 24000, subtype="PCM_16")
        hp_ans.append(ans)

    design = dict(version="m1", lists=lists, pairs=pairs, practice=["p1", "p2"], attention=["x1", "x2"],
                  attention_answer={"x1": "sad", "x2": "surprise"}, headphone_answers=hp_ans,
                  emotions=EMOS)
    (OUT / "design.json").write_text(json.dumps(design, ensure_ascii=False))
    (OUT / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1))
    wav = tmp / "w.wav"
    if wav.exists():
        wav.unlink()
    lv = {}
    for n, k in key.items():
        if k["kind"] == "test" and k["emotion"] == "neutral":
            lv.setdefault(k["cond"], []).append(k["level_db"])
    print("neutral levels by cond:", {c: round(float(np.mean(v)), 1) for c, v in lv.items()})
    print("files:", len(key), "| lists:", [len(x) for x in lists], "| pairs:", len(pairs), "| hp answers:", hp_ans)


if __name__ == "__main__":
    main()
