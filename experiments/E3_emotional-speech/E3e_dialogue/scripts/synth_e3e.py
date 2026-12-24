"""E3e 합성: 대사형 새 문장(results/sentences.json)으로 E3c·E3d와 같은 조건을 다시 만든다.

이 문장들은 프리셋·D-psola·강도 설계에 한 번도 쓰지 않은 완전한 평가용 문장이다(select_sentences.py 참고).
  edge-tts(SunHi):  B 중립, C SSML 프리셋, D = C + PSOLA, DP = B + D-psola (k = 1)       ← synth_e3c.py와 같은 함수
  OpenAI(shimmer):  ON 중립, OI 감정 지시문 + 속도, ODP100 = ON + D-psola(k = 1), ODP050(k = 0.5)  ← synth_e3d.py와 같은 설정
반복: 3회(run1–3). 연습 문장 P01·P02는 run1에서만 만든다(청취 평가 연습용, 분석 제외).
출력: data/E3e_audio/run{r}/{cond}/{sid}_{emo}.wav (git 제외). 이미 있는 파일은 다시 만들지 않는다.
키는 저장소 루트 .env의 OPENAI_API_KEY에서 읽고 출력하지 않는다.

실행: ../../../.venv/bin/python scripts/synth_e3e.py [edge|openai|dsp|all]
"""
from __future__ import annotations

import asyncio
import ast
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import soundfile as sf

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402

_EDGE = C.PROJ / "data" / "pylib_edge_tts_7.3.1"
if _EDGE.exists():
    sys.path.insert(0, str(_EDGE))
sys.path.insert(0, str(C.PROJ / "app" / "tts"))
import prosody as P  # noqa: E402

RES = HERE / "results"
BIG = C.PROJ / "data" / "E3e_audio"
RUNS = 3
SENT = json.loads((RES / "sentences.json").read_text())
TEST = [k for k in SENT if k.startswith("T")]
PRAC = [k for k in SENT if k.startswith("P")]


def ids_for(run):
    return TEST + (PRAC if run == 1 else [])


# ── edge-tts ──
async def _fetch(text, cp, path, sem):
    if path.exists():
        return
    async with sem:
        for i in range(10):
            try:
                mp3 = await P._edge_async(text, cp["rate"], cp["pitch"], cp["volume"], P.VOICE)
                break
            except Exception as e:  # noqa: BLE001
                print("  edge retry", i + 1, type(e).__name__, flush=True)
                await asyncio.sleep(min(3 * (i + 1), 30))
        else:
            raise RuntimeError(f"edge failed: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, P.mp3_to_array(mp3), P.SR, subtype="PCM_16")


async def _gather(jobs):
    sem = asyncio.Semaphore(4)
    await asyncio.gather(*[_fetch(*j, sem) for j in jobs])


def synth_edge():
    for r in range(1, RUNS + 1):
        rd = BIG / f"run{r}"
        jobs = []
        for sid in ids_for(r):
            jobs.append((SENT[sid], P.C_PRESETS["neutral"], rd / "B" / f"{sid}_neutral.wav"))
            for emo in C.EMOS:
                jobs.append((SENT[sid], P.C_PRESETS[emo], rd / "C" / f"{sid}_{emo}.wav"))
        asyncio.run(_gather(jobs))
        print(f"edge run{r} done", flush=True)
        time.sleep(3)


# ── OpenAI ──
def _presets():
    tree = ast.parse((C.PROJ / "app" / "tts" / "app.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "EMOTION_PRESETS":
            return ast.literal_eval(node.value)
    raise RuntimeError("EMOTION_PRESETS not found")


def _key():
    for line in (C.PROJ / ".env").read_text().splitlines():
        m = re.match(r"^OPENAI_API_KEY=(.+)$", line.strip())
        if m:
            return m.group(1).strip()
    raise RuntimeError("OPENAI_API_KEY not in .env")


def _tts(client, text, p, path):
    if path.exists():
        return 0
    for att in range(1, 5):
        try:
            resp = client.audio.speech.create(model="gpt-4o-mini-tts", voice=p["voice"], input=text,
                                              instructions=p["instruction"], speed=float(p["speed"]),
                                              response_format="wav")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(resp.read() if hasattr(resp, "read") else resp.content)
            return 1
        except Exception as e:  # noqa: BLE001
            print("  openai retry", att, type(e).__name__, flush=True)
            time.sleep(2 * att)
    raise RuntimeError(f"openai failed: {path}")


def synth_openai():
    from openai import OpenAI
    client = OpenAI(api_key=_key())
    PR = _presets()
    n = 0
    for r in range(1, RUNS + 1):
        rd = BIG / f"run{r}"
        for sid in ids_for(r):
            n += _tts(client, SENT[sid], PR["중립"], rd / "ON" / f"{sid}_neutral.wav")
            for emo in C.EMOS:
                n += _tts(client, SENT[sid], PR[C.EMO_KO[emo]], rd / "OI" / f"{sid}_{emo}.wav")
        print(f"openai run{r} done (new requests so far {n})", flush=True)
    return n


# ── 로컬 PSOLA (결정적) ──
def _dsp(src, dst, params):
    if dst.exists():
        return
    y, sr = sf.read(src)
    if y.ndim > 1:
        y = y.mean(axis=1)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, P.apply_dsp(y, sr, params), sr, subtype="PCM_16")


def synth_dsp():
    for r in range(1, RUNS + 1):
        rd = BIG / f"run{r}"
        for sid in ids_for(r):
            for emo in C.EMOS:
                _dsp(rd / "C" / f"{sid}_{emo}.wav", rd / "D" / f"{sid}_{emo}.wav", P.D_PRESETS[emo])
                _dsp(rd / "B" / f"{sid}_neutral.wav", rd / "DP" / f"{sid}_{emo}.wav", P.DP_PRESETS[emo])
                _dsp(rd / "ON" / f"{sid}_neutral.wav", rd / "ODP100" / f"{sid}_{emo}.wav", P.DP_PRESETS[emo])
                _dsp(rd / "ON" / f"{sid}_neutral.wav", rd / "ODP050" / f"{sid}_{emo}.wav",
                     P.scale_dsp_params(P.DP_PRESETS[emo], 0.5))
                if (rd / "QN" / f"{sid}_neutral.wav").exists():     # Qwen3-TTS 중립 + STAGE D-psola(qwen_synth.py 이후)
                    _dsp(rd / "QN" / f"{sid}_neutral.wav", rd / "QDP100" / f"{sid}_{emo}.wav", P.DP_PRESETS[emo])
                    # 조율판(QDPt): 개발 문장 청취 조율에서 고른 감정별 강도, 숨소리 잡음 끔
                    kt = {"happy": 1.0, "sad": 0.3, "angry": 0.6, "surprise": 0.6, "fear": 0.6, "neutral": 1.0}[emo]
                    prm = dict(P.scale_dsp_params(P.DP_PRESETS[emo], kt)); prm["breath_snr"] = None
                    _dsp(rd / "QN" / f"{sid}_neutral.wav", rd / "QDPt" / f"{sid}_{emo}.wav", prm)
                if (rd / "QI2" / f"{sid}_{emo}.wav").exists():      # 최종 STAGE(QF): Qwen 지시 v2 + 감정별 강도(조율 2 후 저자 예비 청취에서 2/3로 낮춤: 0.6·0.3·0.6 → 0.4·0.2·0.4; 행복은 SER·예비 청취 모두 놀람 쪽으로 밀려 0)
                    kf = {"happy": 0.0, "sad": 0.2, "angry": 0.4, "surprise": 0.0, "fear": 0.0, "neutral": 0.0}[emo]
                    if kf == 0:
                        import shutil
                        (rd / "QF").mkdir(parents=True, exist_ok=True)
                        if not (rd / "QF" / f"{sid}_{emo}.wav").exists():
                            shutil.copy(rd / "QI2" / f"{sid}_{emo}.wav", rd / "QF" / f"{sid}_{emo}.wav")
                    else:
                        prm = dict(P.scale_dsp_params(P.DP_PRESETS[emo], kf)); prm["breath_snr"] = None
                        _dsp(rd / "QI2" / f"{sid}_{emo}.wav", rd / "QF" / f"{sid}_{emo}.wav", prm)
        print(f"dsp run{r} done", flush=True)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = datetime.now().isoformat(timespec="seconds")
    n_api = 0
    if what in ("edge", "all"):
        synth_edge()
    if what in ("openai", "all"):
        n_api = synth_openai()
    if what in ("dsp", "all"):
        synth_dsp()
    with open(RES / "synth_log.txt", "a") as fh:
        fh.write(f"{t0} → {datetime.now().isoformat(timespec='seconds')} {what}: runs={RUNS}, test={TEST}, practice={PRAC}, "
                 f"openai new requests={n_api}, edge-tts={__import__('edge_tts').__version__}, voice={P.VOICE}\n")
