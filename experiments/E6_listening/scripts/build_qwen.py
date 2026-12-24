"""E6 청취 평가 q1판 자극: 같은 Qwen3-TTS 목소리(Sohee)에서 두 음성화 방식을 비교한다(2026-12-24).

  QI     : 학습형 감정 지시(Qwen3-TTS가 감정 지시를 받아 직접 합성)
  QDP100 : Qwen 중립 음성 + STAGE 운율 처리(D-psola, k = 1)
평가 문장 8개 × 6감정 = 48칸을 두 방식으로 모두 듣는다(96문항). 같은 칸의 두 음성은 페이지에서 10문항 이상 떨어뜨린다.
음량·무음 처리는 build_stimuli.py와 같다((문장 × 조건)마다 중립 기준 이득 하나, 공통 배율로 피크 ≤ −2 dBFS).
볼륨 맞춤 음성은 평가에 없는 문장(P01)의 Qwen 중립 음성이다.
출력: data/listening_qwen/ (a/*.mp3, cal.mp3, key.json[비공개], design.json, index.html)
실행: .venv/bin/python experiments/E6_listening/scripts/build_qwen.py
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_stimuli as B  # noqa: E402  (trim, active_db, read, TEST, EMOS 재사용)

OUT = B.ROOT / "data" / "listening_qwen"
CONDS = ["QI", "QDP100"]
rng = random.Random(20261224)


def main():
    (OUT / "a").mkdir(parents=True, exist_ok=True)
    items = [(c, sid, emo) for sid in B.TEST for emo in B.EMOS for c in CONDS]
    clips, gain = {}, {}
    for c, sid, emo in items:
        y, sr = B.read(B.SRC / c / f"{sid}_{emo}.wav")
        clips[(c, sid, emo)] = (B.trim(y, sr), sr)
    for c, sid, emo in items:
        if (sid, c) not in gain:
            y, sr = B.read(B.SRC / c / f"{sid}_neutral.wav")
            gain[(sid, c)] = -20 - B.active_db(B.trim(y, sr), sr)
    y, sr = B.read(B.SRC / "QN" / f"{B.PRAC[0]}_neutral.wav")
    cal = B.trim(y, sr)
    cal = (cal * 10 ** ((-20 - B.active_db(cal, sr)) / 20), sr)
    scaled = {k: (y * 10 ** (gain[(k[1], k[0])] / 20), sr) for k, (y, sr) in clips.items()}
    scale = min(1.0, B.PEAK / max(max(np.abs(y).max() for y, _ in scaled.values()), np.abs(cal[0]).max()))
    print(f"common peak scale {scale:.3f}")
    ids = list(range(1, len(items) + 1))
    rng.shuffle(ids)
    key, cells = {}, sorted({(sid, emo) for _, sid, emo in items})
    tmp = OUT / "_w.wav"
    for (c, sid, emo), n in zip(items, ids):
        name = f"q{n:03d}"
        y, sr = scaled[(c, sid, emo)]
        sf.write(tmp, y * scale, sr, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-ac", "1", "-ar", "24000", "-b:a", "64k",
                        str(OUT / "a" / f"{name}.mp3")], check=True)
        key[name] = dict(kind="test", cond=c, sid=sid, emotion=emo, level_db=round(B.active_db(y * scale, sr), 2),
                         dur_s=round(len(y) / sr, 2))
    sf.write(tmp, cal[0] * scale, cal[1], subtype="PCM_16")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-ac", "1", "-ar", "24000", "-b:a", "64k", str(OUT / "cal.mp3")],
                   check=True)
    tmp.unlink()
    paired = {n: cells.index((k["sid"], k["emotion"])) for n, k in key.items()}
    assert len(paired) == 96 and all(sum(1 for v in paired.values() if v == c) == 2 for c in range(48))
    design = dict(version="q1", simple=True, lists=[], practice=[], attention=[], attention_answer={}, pairs=[],
                  headphone_answers=[], emotions=B.EMOS, paired_cells=paired)
    (OUT / "design.json").write_text(json.dumps(design, ensure_ascii=False))
    (OUT / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1))
    js = json.dumps(design, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    t = (B.ROOT / "experiments" / "E6_listening" / "page" / "template.html").read_text()
    (OUT / "index.html").write_text(t.replace("{{DESIGN}}", js))
    lv = {c: round(float(np.mean([k["level_db"] for k in key.values() if k["cond"] == c and k["emotion"] == "neutral"])), 1)
          for c in CONDS}
    print("files", len(key), "| neutral level", lv, "| dur mean",
          {c: round(float(np.mean([k["dur_s"] for k in key.values() if k["cond"] == c])), 2) for c in CONDS})


if __name__ == "__main__":
    main()
