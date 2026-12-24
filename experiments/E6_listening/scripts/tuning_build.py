"""조율 페이지 만들기(개발 문장 P01, 평가 문장 아님).
높낮이 조절: Qwen 중립(P01) + D-psola를 강도 k = 0.3 / 0.6 / 1.0으로, 숨소리 잡음은 끔(이전 청취에서 '노이즈가 심하다'는 의견).
Qwen 지시: tuning_synth_qwen.py의 v1–v3.
음량: 높낮이 조절은 중립 기준 이득 하나(감정 간 음량 차이 유지), Qwen 지시는 클립마다 −20 dBFS. 공통 배율로 피크 ≤ −2 dBFS.
출력: data/tuning_dev/(a/*.mp3, tuning.html)
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np, soundfile as sf
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_stimuli as B  # noqa: E402
sys.path.insert(0, str(ROOT / "app" / "tts"))
import prosody as P  # noqa: E402
D = ROOT / "data" / "tuning_dev"; (D / "a").mkdir(parents=True, exist_ok=True)
EMOS = ["happy", "sad", "angry", "surprise", "fear"]
KS = [0.3, 0.6, 1.0]
y0, sr = B.read(ROOT / "data/E3e_audio/run1/QN/P01_neutral.wav")
clips = {}
g0 = -20 - B.active_db(B.trim(y0, sr), sr)
for e in EMOS:
    for i, k in enumerate(KS, 1):
        prm = dict(P.scale_dsp_params(P.DP_PRESETS[e], k)); prm["breath_snr"] = None
        z = B.trim(P.apply_dsp(y0, sr, prm), sr)
        clips[f"p_{e}_{i}"] = (z * 10 ** (g0 / 20), sr)
    for i in (1, 2, 3):
        y, s2 = B.read(D / "raw" / f"QI_{e}_v{i}.wav"); z = B.trim(y, s2)
        clips[f"q_{e}_{i}"] = (z * 10 ** ((-20 - B.active_db(z, s2)) / 20), s2)
scale = min(1.0, B.PEAK / max(np.abs(y).max() for y, _ in clips.values()))
tmp = D / "_w.wav"
for n, (y, s2) in clips.items():
    sf.write(tmp, y * scale, s2, subtype="PCM_16")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-ac", "1", "-ar", "24000", "-b:a", "64k", str(D / "a" / f"{n}.mp3")], check=True)
tmp.unlink()
print("clips", len(clips), "scale", round(scale, 3))
