"""E3f 탐색(개발용 문장만): 지시문 음성 위에 STAGE 운율을 얹는 '혼합' 방식이 각성·정서가 전달을 돕는지 본다.

가설: 지시문(OI)은 음높이를 거의 바꾸지 않지만 목소리 질감(정서가 단서)은 조금 바꿀 수 있고, STAGE의 D-psola는
음높이·속도(각성 단서)를 바꾼다. 둘을 합치면(OI + D-psola) 각성과 정서가가 함께 전달될 수 있다.
평가 문장(E3e)은 건드리지 않고, 프리셋을 정할 때 쓰던 개발용 문장 S03–S06에서만 본다(1회 합성).

조건
  ON     : OpenAI 중립(기준)
  OI     : OpenAI 감정 지시문 + 속도
  ODP100 : ON + D-psola(k = 1)                 (현재 STAGE)
  OIDP   : OI + D-psola, 템포는 1로 둠(지시문의 속도 설정과 겹치지 않게)
  OIDPF  : OI + D-psola 그대로(템포 포함)
지표: 주 SER 범주 정확도, 각성·정서가 일치(Russell 순환 모형), 화자 유사도(ON 기준, 중립 제외), SQUIM MOS
실행: .venv/bin/python experiments/E3_emotional-speech/E3f_hybrid_dev/scripts/explore.py
"""
from __future__ import annotations

import ast
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402

sys.path.insert(0, str(C.PROJ / "app" / "tts"))
import prosody as P  # noqa: E402

BIG = C.PROJ / "data" / "E3f_audio"
RES = HERE / "results"
RES.mkdir(parents=True, exist_ok=True)
NMR = C.AUDIO / "B" / "S05_neutral.wav"
VA = {"happy": (1, 1), "angry": (-1, 1), "fear": (-1, 1), "surprise": (0, 1), "sad": (-1, -1), "neutral": (0, 0)}


def presets():
    tree = ast.parse((C.PROJ / "app" / "tts" / "app.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "EMOTION_PRESETS":
            return ast.literal_eval(node.value)


def key():
    for line in (C.PROJ / ".env").read_text().splitlines():
        m = re.match(r"^OPENAI_API_KEY=(.+)$", line.strip())
        if m:
            return m.group(1).strip()


def tts(client, text, p, path):
    if path.exists():
        return
    for att in range(1, 5):
        try:
            r = client.audio.speech.create(model="gpt-4o-mini-tts", voice=p["voice"], input=text, instructions=p["instruction"],
                                           speed=float(p["speed"]), response_format="wav")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(r.read() if hasattr(r, "read") else r.content)
            return
        except Exception as e:  # noqa: BLE001
            print("  retry", att, type(e).__name__, flush=True)
            time.sleep(2 * att)
    raise RuntimeError(path)


def dsp(src, dst, params):
    if dst.exists():
        return
    y, sr = sf.read(src)
    y = y.mean(1) if y.ndim > 1 else y
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, P.apply_dsp(y, sr, params), sr, subtype="PCM_16")


def main():
    from openai import OpenAI
    client, PR = OpenAI(api_key=key()), presets()
    for sid in C.DEV:
        tts(client, C.SENTENCES[sid], PR["중립"], BIG / "ON" / f"{sid}_neutral.wav")
        for emo in C.EMOS:
            tts(client, C.SENTENCES[sid], PR[C.EMO_KO[emo]], BIG / "OI" / f"{sid}_{emo}.wav")
            dsp(BIG / "ON" / f"{sid}_neutral.wav", BIG / "ODP100" / f"{sid}_{emo}.wav", P.DP_PRESETS[emo])
            dsp(BIG / "OI" / f"{sid}_{emo}.wav", BIG / "OIDP" / f"{sid}_{emo}.wav", dict(P.DP_PRESETS[emo], tempo=1.0))
            dsp(BIG / "OI" / f"{sid}_{emo}.wav", BIG / "OIDPF" / f"{sid}_{emo}.wav", P.DP_PRESETS[emo])
    rows = []
    ref = {sid: C.spk_embed(BIG / "ON" / f"{sid}_neutral.wav") for sid in C.DEV}
    for cond in ("OI", "ODP100", "OIDP", "OIDPF"):
        for sid in C.DEV:
            for emo in C.EMOS:
                f = BIG / cond / f"{sid}_{emo}.wav"
                s = C.ser_emotion2vec(f)
                a = C.acoustic_features(f, C.SENTENCES[sid])
                rows.append(dict(cond=cond, sid=sid, emotion=emo, pred=s["pred9"], f0=a["f0_mean_hz"], hf=a["hf_ratio_db"],
                                 rate=a["rate_syl_per_s"], spk=float(C.spk_embed(f) @ ref[sid]), mos=C.squim(f, NMR)["squim_mos"]))
    d = pd.DataFrame(rows)
    d["correct"] = (d.pred == d.emotion).astype(int)
    d.to_csv(RES / "per_file.csv", index=False)
    nn = d[d.emotion != "neutral"].copy()
    nn["ar_ok"] = [VA[t][1] == VA.get(p, (9, 9))[1] for t, p in zip(nn.emotion, nn.pred)]
    nn["va_ok"] = [VA[t][0] == VA.get(p, (9, 9))[0] for t, p in zip(nn.emotion, nn.pred)]
    summ = nn.groupby("cond").agg(acc5=("correct", "mean"), arousal=("ar_ok", "mean"), valence=("va_ok", "mean"),
                                  spk=("spk", "mean"), mos=("mos", "mean"))
    summ["acc6"] = d.groupby("cond").correct.mean()
    summ.round(3).to_csv(RES / "summary.csv")
    print(summ.round(2).to_string())
    print(d.pivot_table(index="cond", columns="emotion", values="correct").round(2).to_string())


if __name__ == "__main__":
    main()
