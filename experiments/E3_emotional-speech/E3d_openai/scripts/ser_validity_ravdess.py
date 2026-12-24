"""SER 타당성 점검: 사람이 감정을 실어 말한 음성(RAVDESS 발화, 배우 24명)에 E3와 같은 두 SER을 돌린다.

목적: 합성 음성에서 독립 SER(wav2vec2-ER)이 중립 외 감정을 거의 못 읽은 것(E3c, E3d)이
      '합성 음성의 감정이 약해서'인지 '이 SER이 그런 판정을 못 해서'인지 가르기 위한 기준값.
대상: RAVDESS 음성·영상 발화(modality 01, vocal channel 01=speech) 중 감정 01 중립, 03 행복, 04 슬픔,
      05 분노, 06 두려움, 08 놀람(02 차분, 07 혐오 제외). 강도 1(보통)·2(강함) 모두.
처리: ffmpeg로 16 kHz 모노 WAV 추출(data/ravdess/audio_16k, git 제외) → common.ser_emotion2vec, ser_w2v.
지표: 주 SER 9클래스 argmax→6감정 정확도(E3의 correct9와 같은 정의), 독립 SER 4감정 정확도와 중립 외 재현율.

실행: ../../../.venv/bin/python scripts/ser_validity_ravdess.py
출력: results/ser_validity_ravdess_per_file.csv, results/ser_validity_ravdess_summary.csv
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402

RES = HERE / "results"
VID = C.PROJ / "data" / "ravdess" / "videos"
AUD = C.PROJ / "data" / "ravdess" / "audio_16k"
EMO = {"01": "neutral", "03": "happy", "04": "sad", "05": "angry", "06": "fear", "08": "surprise"}
FOUR = ["happy", "sad", "angry", "neutral"]


def extract(mp4: Path) -> Path:
    out = AUD / (mp4.stem + ".wav")
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mp4), "-vn", "-ac", "1", "-ar", "16000", str(out)],
                       check=True)
    return out


def main():
    rows = []
    files = sorted(p for p in VID.glob("Actor_*/*.mp4") if p.stem.split("-")[2] in EMO and p.stem[:5] == "01-01")
    for i, mp4 in enumerate(files):
        parts = mp4.stem.split("-")
        wav = extract(mp4)
        e = C.ser_emotion2vec(wav)
        w = C.ser_w2v(wav)
        emo = EMO[parts[2]]
        rows.append(dict(file=mp4.stem, actor=int(parts[6]), emotion=emo, intensity=int(parts[3]),
                         e2v_pred9=e["pred9"], w2v_pred=w["pred"],
                         correct9=int(e["pred9"] == emo), w2v_correct=int(w["pred"] == emo)))
        if i % 100 == 0:
            print(f"  {i}/{len(files)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "ser_validity_ravdess_per_file.csv", index=False)

    out = []
    for inten, g in [("all", df), ("normal", df[df.intensity == 1]), ("strong", df[df.intensity == 2])]:
        g4 = g[g.emotion.isin(FOUR)]
        gn = g[g.emotion.isin(["happy", "sad", "angry"])]
        d = dict(intensity=inten, n=len(g), main_acc6=g.correct9.mean(), ind_acc4=g4.w2v_correct.mean(),
                 ind_nonneu=gn.w2v_correct.mean(), ind_neutral_pred_share=(g4.w2v_pred == "neutral").mean())
        for emo in EMO.values():
            d[f"main_{emo}"] = g[g.emotion == emo].correct9.mean()
            if emo in FOUR:
                d[f"ind_{emo}"] = g[g.emotion == emo].w2v_correct.mean()
        out.append(d)
    summ = pd.DataFrame(out)
    summ.to_csv(RES / "ser_validity_ravdess_summary.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
