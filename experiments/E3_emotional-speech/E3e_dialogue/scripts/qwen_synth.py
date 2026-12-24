"""E3e 보강: 감정 표현을 학습한 오픈 TTS(Qwen3-TTS-12Hz-1.7B-CustomVoice, Apache-2.0)와 비교하기 위한 합성.

이 스크립트는 별도 가상환경(data/third_party/qwen-venv)에서 실행한다(앱·실험 .venv와 의존성 분리).
  QN : 한국어 화자 Sohee, 중립 지시("Speak in a calm, neutral tone.")   — 문장마다 1개
  QI : 같은 화자, 감정 지시(아래 INSTRUCT)                              — 학습된 감정 제어
  (QDP100 = QN + STAGE D-psola 는 메인 .venv에서 synth_e3e.py 의 dsp 단계로 만든다)
평가 문장 8개(T01–T06, T09, T10) × 6감정, 3회 반복. 출력: data/E3e_audio/run{r}/{QN,QI}/
지시문은 모델 카드 예시에 맞춰 영어로 썼다(중국어·영어 지시 예시만 제공됨).

실행: data/third_party/qwen-venv/bin/python experiments/E3_emotional-speech/E3e_dialogue/scripts/qwen_synth.py [runs=3]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parents[1]
MODEL = ROOT / "data" / "third_party" / "models" / "Qwen3-TTS-12Hz-1.7B-CustomVoice"
OUT = ROOT / "data" / "E3e_audio"
SENT = json.loads((HERE / "results" / "sentences.json").read_text())
TEST = sorted(k for k in SENT if k.startswith("T"))
SPEAKER = "Sohee"
EMOS = ["happy", "sad", "angry", "surprise", "fear", "neutral"]
INSTRUCT = {
    "happy": "Speak happily, with a bright and joyful tone.",
    "sad": "Speak sadly, in a low and sorrowful tone.",
    "angry": "Speak angrily, with a harsh and forceful tone.",
    "surprise": "Speak with great surprise, sounding astonished.",
    "fear": "Speak fearfully, with a trembling and frightened tone.",
    "neutral": "Speak in a calm, neutral tone.",
}


def main(runs=3):
    from qwen_tts import Qwen3TTSModel
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    t0 = time.time()
    model = Qwen3TTSModel.from_pretrained(str(MODEL), device_map=dev, dtype=torch.float32 if dev == "cpu" else torch.float16)
    print("loaded on", dev, f"{time.time() - t0:.1f}s", "speakers:", model.get_supported_speakers(), flush=True)
    n = 0
    for r in range(1, runs + 1):
        for sid in TEST:
            jobs = [(OUT / f"run{r}" / "QN" / f"{sid}_neutral.wav", INSTRUCT["neutral"])]
            jobs += [(OUT / f"run{r}" / "QI" / f"{sid}_{e}.wav", INSTRUCT[e]) for e in EMOS]
            for path, ins in jobs:
                if path.exists():
                    continue
                t1 = time.time()
                wavs, sr = model.generate_custom_voice(text=SENT[sid], language="Korean", speaker=SPEAKER, instruct=ins)
                path.parent.mkdir(parents=True, exist_ok=True)
                sf.write(path, wavs[0], sr, subtype="PCM_16")
                n += 1
                if n % 10 == 1:
                    print(f"  run{r} {sid} {path.parent.name} {time.time() - t1:.1f}s", flush=True)
        print(f"run{r} done ({n} new)", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
