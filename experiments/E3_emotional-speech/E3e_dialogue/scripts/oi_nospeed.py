"""E3e 보강(심사 지적): 지시문 조건(OI)에 저자가 정한 감정별 속도값(행복 1.22 등)이 함께 들어가 있었다.
'지시문 방식은 속도만 바뀐다'가 우리 설정 탓인지 보려고, 속도를 1.0으로 고정하고 지시문만 준 조건(OIN)을 만든다.
평가 문장 8개 × 6감정, run1만(48요청). 측정은 measure_e3e.py와 같은 함수(주 SER, F0, 화자 유사도, MOS).
실행: ../../../.venv/bin/python scripts/oi_nospeed.py
"""
from __future__ import annotations

import ast
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402

BIG = C.PROJ / "data" / "E3e_audio" / "run1"
RES = HERE / "results"
SENT = json.loads((RES / "sentences.json").read_text())
TEST = sorted(k for k in SENT if k.startswith("T"))
NMR = C.AUDIO / "B" / "S05_neutral.wav"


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


def main():
    from openai import OpenAI
    client, PR = OpenAI(api_key=key()), presets()
    for sid in TEST:
        for emo in C.EMOS:
            f = BIG / "OIN" / f"{sid}_{emo}.wav"
            if f.exists():
                continue
            p = PR[C.EMO_KO[emo]]
            for att in range(1, 5):
                try:
                    r = client.audio.speech.create(model="gpt-4o-mini-tts", voice=p["voice"], input=SENT[sid],
                                                   instructions=p["instruction"], speed=1.0, response_format="wav")
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_bytes(r.read() if hasattr(r, "read") else r.content)
                    break
                except Exception as e:  # noqa: BLE001
                    print("retry", att, type(e).__name__, flush=True)
                    time.sleep(2 * att)
    rows = []
    for cond in ("OIN", "OI", "ODP100"):
        for sid in TEST:
            ref = C.spk_embed(BIG / "ON" / f"{sid}_neutral.wav")
            for emo in C.EMOS:
                f = BIG / cond / f"{sid}_{emo}.wav"
                a = C.acoustic_features(f, SENT[sid])
                rows.append(dict(cond=cond, sid=sid, emotion=emo, pred=C.ser_emotion2vec(f)["pred9"], f0=a["f0_mean_hz"],
                                 f0_sd=a["f0_sd_st"], rate=a["rate_syl_per_s"], spk=float(C.spk_embed(f) @ ref),
                                 mos=C.squim(f, NMR)["squim_mos"]))
    d = pd.DataFrame(rows)
    d["correct"] = (d.pred == d.emotion).astype(int)
    d.to_csv(RES / "oi_nospeed_run1.csv", index=False)
    nn = d[d.emotion != "neutral"]
    print(pd.DataFrame({"acc": d.groupby("cond").correct.mean(), "acc5": nn.groupby("cond").correct.mean(),
                        "spk": nn.groupby("cond").spk.mean(), "mos": d.groupby("cond").mos.mean()}).round(3))
    print(d.pivot_table(index="cond", columns="emotion", values="f0").round(0))
    print(d.pivot_table(index="cond", columns="emotion", values="rate").round(1))


if __name__ == "__main__":
    main()
