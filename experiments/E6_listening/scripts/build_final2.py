"""E6 청취 평가 f2판(최종 STAGE, 2026-12-24). Qwen3-TTS 한 목소리(Sohee), 약 7분.

개발 문장 청취 조율(저자, data/tuning_dev, 결과 코드 TUNE1)에서 다섯 감정 모두 Qwen 자세한 감정 지시(v2)가 높낮이 조절보다
자연스럽고 감정이 잘 느껴진다고 판단하여, 최종 STAGE의 음성화를 Qwen 지시 v2(QI2)로 정하였다(중립은 차분한 중립 지시).
  조율 2(TUNE2)에서 Qwen 위에 STAGE 높낮이 조절을 감정별로 더하기로 함: 행복 0.6, 슬픔 0.3, 분노 0.6, 놀람·두려움·중립 0(f2판).
  f3판: 저자 예비 청취(f2)와 SER에서 행복이 놀람 쪽으로 밀려 행복 0, 나머지는 2/3로 낮춤(슬픔 0.2, 분노 0.4).
  1부(감정 고르기, 24문항): 최종 STAGE 음성 QF(= Qwen 지시 v2 + 감정별 강도 조절), 문장 T02·T04·T06·T10 × 6감정
  2부(두 음성 비교, 8쌍): 슬픔·분노에서 QF와 QI2(Qwen만) 중 "어느 쪽이 더 자연스럽게 ○○하게 들리나요?",
      문장 T01·T03·T05·T09 × 2감정
음량·무음 처리는 build_stimuli.py와 같다. 출력: data/listening_final/ (a/*.mp3, cal.mp3, key.json[비공개], index.html)
실행: .venv/bin/python experiments/E6_listening/scripts/build_final2.py
"""
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_stimuli as B  # noqa: E402

OUT = B.ROOT / "data" / "listening_final"
EMOS = B.EMOS
SET1, SET2 = ["T02", "T04", "T06", "T10"], ["T01", "T03", "T05", "T09"]
rng = random.Random(20261225)


def main():
    (OUT / "a").mkdir(parents=True, exist_ok=True)
    PE = ["sad", "angry"]   # 2부: STAGE 강도 조절이 더해지는 감정만(나머지는 두 음성이 같음)
    items = [("QF", s, e) for s in SET1 for e in EMOS] + [(c, s, e) for s in SET2 for e in PE for c in ("QF", "QI2")]
    clips, gain = {}, {}
    for c, s, e in items:
        y, sr = B.read(B.SRC / c / f"{s}_{e}.wav")
        clips[(c, s, e)] = (B.trim(y, sr), sr)
        if (s, c) not in gain:
            y2, sr2 = B.read(B.SRC / c / f"{s}_neutral.wav")
            gain[(s, c)] = -20 - B.active_db(B.trim(y2, sr2), sr2)
    y, sr = B.read(B.SRC / "QN" / f"{B.PRAC[0]}_neutral.wav")
    cal = B.trim(y, sr)
    cal = cal * 10 ** ((-20 - B.active_db(cal, sr)) / 20)
    scaled = {k: (y * 10 ** (gain[(k[1], k[0])] / 20), sr) for k, (y, sr) in clips.items()}
    scale = min(1.0, B.PEAK / max(max(np.abs(y).max() for y, _ in scaled.values()), np.abs(cal).max()))
    ids = list(range(1, len(items) + 1))
    rng.shuffle(ids)
    key, name = {}, {}
    tmp = OUT / "_w.wav"
    for k, n in zip(items, ids):
        nm = f"f{n:03d}"
        y, sr = scaled[k]
        sf.write(tmp, y * scale, sr, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-ac", "1", "-ar", "24000", "-b:a", "64k", str(OUT / "a" / f"{nm}.mp3")], check=True)
        key[nm] = dict(kind="test", cond=k[0], sid=k[1], emotion=k[2], level_db=round(B.active_db(y * scale, sr), 2), dur_s=round(len(y) / sr, 2))
        name[k] = nm
    sf.write(tmp, cal * scale, sr, subtype="PCM_16")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-ac", "1", "-ar", "24000", "-b:a", "64k", str(OUT / "cal.mp3")], check=True)
    tmp.unlink()
    b1 = [name[("QF", s, e)] for s in SET1 for e in EMOS]
    pairs = [dict(tag="QF_vs_QI2", emo=e, a=name[("QF", s, e)], b=name[("QI2", s, e)]) for s in SET2 for e in PE]
    design = dict(version="f3", simple=True, lists=[], practice=[], attention=[], attention_answer={}, headphone_answers=[],
                  emotions=EMOS, b1_items=b1, pairs=pairs, pair_q2=False, pair_q1_natural=True)
    (OUT / "design.json").write_text(json.dumps(design, ensure_ascii=False))
    (OUT / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1))
    js = json.dumps(design, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    t = (B.ROOT / "experiments" / "E6_listening" / "page" / "template.html").read_text()
    (OUT / "index.html").write_text(t.replace("{{DESIGN}}", js))
    print("files", len(key), "| scale", round(scale, 3), "| b1", len(b1), "pairs", len(pairs))


if __name__ == "__main__":
    main()
