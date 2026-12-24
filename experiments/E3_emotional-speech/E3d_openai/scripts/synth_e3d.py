"""E3d 합성: 현재 앱의 OpenAI 경로(gpt-4o-mini-tts + 감정 지시문)로 E3 평가 문장을 합성한다.

조건 (모두 앱 app/tts/app.py 의 EMOTION_PRESETS 를 그대로 쓴다: 음성 shimmer, 감정별 지시문·속도)
  ON : 중립 프리셋(지시문·속도)으로 문장마다 한 번. 화자 유사도·MOS 기준이자, B처럼 구성상 우연 수준인 통제.
  OI : 감정별 지시문(instructions) + 속도. 문장부호 재작성 없음.
  OIR: 앱 기본 경로 전체. gpt-4o-mini 가 단어는 그대로 두고 문장부호·쉼만 고친 문장(rewrite_with_instruction 과
       같은 프롬프트, temperature 0.2, 글자가 바뀌면 원문 사용)을 OI 와 같은 설정으로 합성.
평가 문장 8개(E3 TEST) × 6감정, 3회 반복(run1–3). 출력은 WAV(24 kHz) → data/E3d_audio/run{r}/{cond}/.
키는 저장소 루트 .env 의 OPENAI_API_KEY 에서 읽고, 화면·로그에 쓰지 않는다.

실행: ../../../.venv/bin/python scripts/synth_e3d.py [runs=3]
"""
from __future__ import annotations

import ast
import csv
import re
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402

OUT = C.PROJ / "data" / "E3d_audio"
RES = HERE / "results"
RES.mkdir(parents=True, exist_ok=True)
MODEL_TTS, MODEL_RW = "gpt-4o-mini-tts", "gpt-4o-mini"


def load_presets():
    """app.py 의 EMOTION_PRESETS 를 import 부작용 없이 읽는다."""
    src = (C.PROJ / "app" / "tts" / "app.py").read_text()
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "EMOTION_PRESETS":
            return ast.literal_eval(node.value)
    raise RuntimeError("EMOTION_PRESETS not found")


def load_key():
    for line in (C.PROJ / ".env").read_text().splitlines():
        m = re.match(r"^OPENAI_API_KEY=(.+)$", line.strip())
        if m:
            return m.group(1).strip()
    raise RuntimeError("OPENAI_API_KEY not in .env")


def letters(s):  # app._normalize_letters 와 같은 취지: 한글·영숫자만 비교
    return "".join(ch for ch in unicodedata.normalize("NFC", s) if ch.isalnum())


def rewrite(client, text, instruction):
    sys_msg = ("너는 내레이션 연출가다. 주어진 한국어 문장의 '단어'는 절대 바꾸지 말고 "
               "문장부호(쉼표, 마침표, 말줄임표 …, 대시 —, 줄바꿈)와 공백만 조정해 감정을 표현하라. "
               "단어 추가/삭제/치환 금지. 이모지/효과음/설명 금지. 결과 텍스트만 출력.")
    user = ("[감정 연출 지시]\n" + instruction + "\n\n[원문]\n" + text + "\n\n"
            "[요청]\n- 단어 유지\n- 부호/쉼/리듬만 조정\n- 결과 텍스트만 출력")
    r = client.chat.completions.create(model=MODEL_RW, temperature=0.2,
                                       messages=[{"role": "system", "content": sys_msg},
                                                 {"role": "user", "content": user}])
    out = (r.choices[0].message.content or "").strip()
    return (out, True) if letters(out) == letters(text) else (text, False)


def tts(client, text, p, path):
    for att in range(1, 5):
        try:
            resp = client.audio.speech.create(model=MODEL_TTS, voice=p["voice"], input=text,
                                              instructions=p["instruction"], speed=float(p["speed"]),
                                              response_format="wav")
            data = resp.read() if hasattr(resp, "read") else resp.content
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            return att
        except Exception as e:  # 네트워크·429: 잠시 쉬고 재시도 (오류 문구에 키는 없다)
            print("  retry", att, type(e).__name__, flush=True)
            time.sleep(2 * att)
    raise RuntimeError(f"failed: {path}")


def main(runs=3):
    from openai import OpenAI
    client = OpenAI(api_key=load_key())
    P = load_presets()
    log = []
    for r in range(1, runs + 1):
        for sid in C.TEST:
            text = C.SENTENCES[sid]
            f = OUT / f"run{r}" / "ON" / f"{sid}_neutral.wav"
            if not f.exists():
                tts(client, text, P["중립"], f)
            for emo in C.EMOS:
                p = P[C.EMO_KO[emo]]
                f = OUT / f"run{r}" / "OI" / f"{sid}_{emo}.wav"
                if not f.exists():
                    tts(client, text, p, f)
                f = OUT / f"run{r}" / "OIR" / f"{sid}_{emo}.wav"
                if not f.exists():
                    rw, ok = rewrite(client, text, p["instruction"])
                    tts(client, rw, p, f)
                    log.append(dict(run=r, sid=sid, emotion=emo, rewrite_ok=int(ok), text=rw,
                                    t=datetime.now().isoformat(timespec="seconds")))
            print(f"run{r} {sid} done", flush=True)
    if log:
        new = not (RES / "rewrites.csv").exists()
        with open(RES / "rewrites.csv", "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(log[0]))
            if new:
                w.writeheader()
            w.writerows(log)
    (RES / "synth_meta.txt").write_text(
        f"finished {datetime.now().isoformat(timespec='seconds')}\nmodel_tts={MODEL_TTS} model_rewrite={MODEL_RW}\n"
        f"runs={runs} sentences={C.TEST}\nvoice=shimmer, presets=app/tts/app.py EMOTION_PRESETS\n")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
