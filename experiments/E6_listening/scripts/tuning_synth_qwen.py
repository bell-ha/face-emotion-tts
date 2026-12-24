"""조율용(개발 문장 P01) Qwen 학습형 지시 변형 합성. qwen-venv에서 실행.
감정마다 지시문 3가지: v1 = 기존 영어, v2 = 더 구체적인 영어, v3 = 한국어. 평가 문장은 쓰지 않는다.
실행: data/third_party/qwen-venv/bin/python experiments/E6_listening/scripts/tuning_synth_qwen.py
"""
import json
from pathlib import Path
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel
ROOT = Path(__file__).resolve().parents[3]
S = json.loads((ROOT / "experiments/E3_emotional-speech/E3e_dialogue/results/sentences.json").read_text())
OUT = ROOT / "data" / "tuning_dev" / "raw"
INS = {
    "happy": ["Speak happily, with a bright and joyful tone.",
              "Sound genuinely happy and excited, with a warm smiling voice and lively, rising intonation.",
              "밝고 신나는 목소리로, 웃으면서 기쁘게 말해 주세요."],
    "sad": ["Speak sadly, in a low and sorrowful tone.",
            "Sound deeply sad and disappointed, speaking softly and slowly with a heavy, tearful voice.",
            "슬프고 힘없는 목소리로, 낮고 천천히 말해 주세요."],
    "angry": ["Speak angrily, with a harsh and forceful tone.",
              "Sound clearly angry and irritated, with a tense, sharp voice and strong emphasis.",
              "화가 난 목소리로, 단호하고 날카롭게 말해 주세요."],
    "surprise": ["Speak with great surprise, sounding astonished.",
                 "Sound genuinely surprised and amazed, with a sudden high pitch and wide-eyed energy.",
                 "깜짝 놀란 목소리로, 믿기지 않는다는 듯이 말해 주세요."],
    "fear": ["Speak fearfully, with a trembling and frightened tone.",
             "Sound scared and anxious, whispering a little, with a shaky, tense, hurried voice.",
             "겁에 질린 목소리로, 떨면서 불안하게 말해 주세요."],
}
m = Qwen3TTSModel.from_pretrained(str(ROOT / "data/third_party/models/Qwen3-TTS-12Hz-1.7B-CustomVoice"), device_map="mps", dtype=torch.float16)
OUT.mkdir(parents=True, exist_ok=True)
(ROOT / "data" / "tuning_dev" / "instructions.json").write_text(json.dumps(INS, ensure_ascii=False, indent=1))
for emo, lst in INS.items():
    for i, ins in enumerate(lst, 1):
        f = OUT / f"QI_{emo}_v{i}.wav"
        if f.exists():
            continue
        w, sr = m.generate_custom_voice(text=S["P01"], language="Korean", speaker="Sohee", instruct=ins)
        sf.write(f, w[0], sr, subtype="PCM_16")
        print(f.name, round(len(w[0]) / sr, 2), "s", flush=True)
