"""조율 2(개발 문장 P01): Qwen 지시 v2 음성 위에 STAGE 높낮이 조절을 살짝 더하면 나은지 본다.
감정마다 세 가지: Qwen만 / Qwen + D-psola 강도 0.3 / 0.6 (숨소리 잡음 끔). 음량은 감정마다 'Qwen만'을 −20 dBFS로 맞춘 이득을
세 음성에 같이 적용(상대 음량 유지), 공통 배율로 피크 ≤ −2 dBFS. 출력: data/tuning_dev/a2/, tuning2.html
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np, soundfile as sf
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_stimuli as B  # noqa: E402
sys.path.insert(0, str(ROOT / "app" / "tts"))
import prosody as P  # noqa: E402
D = ROOT / "data" / "tuning_dev"; (D / "a2").mkdir(parents=True, exist_ok=True)
EMOS = ["happy", "sad", "angry", "surprise", "fear"]
clips = {}
for e in EMOS:
    y, sr = B.read(D / "raw" / f"QI_{e}_v2.wav")
    g = -20 - B.active_db(B.trim(y, sr), sr)
    for i, k in enumerate([0.0, 0.3, 0.6], 1):
        if k == 0:
            z = y
        else:
            prm = dict(P.scale_dsp_params(P.DP_PRESETS[e], k)); prm["breath_snr"] = None
            z = P.apply_dsp(y, sr, prm)
        clips[f"m_{e}_{i}"] = (B.trim(z, sr) * 10 ** (g / 20), sr)
scale = min(1.0, B.PEAK / max(np.abs(y).max() for y, _ in clips.values()))
tmp = D / "_w.wav"
for n, (y, sr) in clips.items():
    sf.write(tmp, y * scale, sr, subtype="PCM_16")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-ac", "1", "-ar", "24000", "-b:a", "64k", str(D / "a2" / f"{n}.mp3")], check=True)
tmp.unlink()
print("clips", len(clips), "scale", round(scale, 3))
