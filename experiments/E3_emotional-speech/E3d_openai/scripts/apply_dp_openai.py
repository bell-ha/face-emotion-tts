"""E3d 추가 조건: OpenAI 중립 음성(ON)에 STAGE의 화자 보존형 PSOLA(D-psola)를 로컬에서 적용한다(추가 API 비용 없음).

다른 엔진에서의 효과 확인: STAGE의 운율 후처리 층이 edge-tts가 아닌 엔진에서도 효과를 내는지 본다.
  ODP100: D-psola, k = 1   (앱 프리셋 '균형')
  ODP050: D-psola, k = 0.5 (앱 프리셋 '목소리 보존')
app/tts/prosody.py 의 DP_PRESETS, scale_dsp_params, apply_dsp 를 그대로 쓴다(edge 경로와 같은 함수·값).

실행: ../../../.venv/bin/python scripts/apply_dp_openai.py → data/E3d_audio/run{r}/ODP100|ODP050/
"""
from __future__ import annotations

import sys
from pathlib import Path

import soundfile as sf

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402

sys.path.insert(0, str(C.PROJ / "app" / "tts"))
import prosody as P  # noqa: E402

BIG = C.PROJ / "data" / "E3d_audio"


def main():
    n = 0
    for run_dir in sorted(BIG.glob("run*")):
        for sid in C.TEST:
            y, sr = sf.read(run_dir / "ON" / f"{sid}_neutral.wav")
            if y.ndim > 1:
                y = y.mean(axis=1)
            for k, cond in ((1.0, "ODP100"), (0.5, "ODP050")):
                for emo in C.EMOS:
                    out = run_dir / cond / f"{sid}_{emo}.wav"
                    if out.exists():
                        continue
                    base = P.DP_PRESETS[emo]
                    z = P.apply_dsp(y, sr, base if k == 1.0 else P.scale_dsp_params(base, k))
                    out.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(out, z, sr, subtype="PCM_16")
                    n += 1
        print(run_dir.name, "done", flush=True)
    print("written", n)


if __name__ == "__main__":
    main()
