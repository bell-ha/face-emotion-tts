"""최종 STAGE 음성화(2026-12-24): 개발 문장(P01) 청취 조율에서 고른 'Qwen 자세한 영어 지시(v2)'로 평가 문장을 합성한다.
조율 결과(저자, 개발 문장 P01): 다섯 감정 모두 높낮이 조절보다 Qwen 지시가 낫고, 지시문은 모두 v2(data/tuning_dev/instructions.json).
  QI2: 감정 지시 v2 (행복·슬픔·분노·놀람·두려움). 중립은 기존 QN(차분한 중립 지시)을 그대로 쓴다.
qwen-venv에서 실행. 평가 문장 8개 × 5감정 × 3회. 출력: data/E3e_audio/run{r}/QI2/
실행: data/third_party/qwen-venv/bin/python experiments/E3_emotional-speech/E3e_dialogue/scripts/qwen_synth_v2.py
"""
import json, shutil
from pathlib import Path
import soundfile as sf, torch
from qwen_tts import Qwen3TTSModel
ROOT = Path(__file__).resolve().parents[4]
S = json.loads((ROOT / "experiments/E3_emotional-speech/E3e_dialogue/results/sentences.json").read_text())
TEST = sorted(k for k in S if k.startswith("T"))
INS = {e: v[1] for e, v in json.loads((ROOT / "data/tuning_dev/instructions.json").read_text()).items()}
m = Qwen3TTSModel.from_pretrained(str(ROOT / "data/third_party/models/Qwen3-TTS-12Hz-1.7B-CustomVoice"), device_map="mps", dtype=torch.float16)
for r in (1, 2, 3):
    d = ROOT / "data" / "E3e_audio" / f"run{r}"
    for sid in TEST:
        src = d / "QN" / f"{sid}_neutral.wav"
        (d / "QI2").mkdir(parents=True, exist_ok=True)
        shutil.copy(src, d / "QI2" / f"{sid}_neutral.wav")
        for e, ins in INS.items():
            f = d / "QI2" / f"{sid}_{e}.wav"
            if f.exists():
                continue
            w, sr = m.generate_custom_voice(text=S[sid], language="Korean", speaker="Sohee", instruct=ins)
            sf.write(f, w[0], sr, subtype="PCM_16")
    print("run", r, "done", flush=True)
