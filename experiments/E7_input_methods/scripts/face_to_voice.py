"""E7 보강: 표정에서 목소리까지의 의도 전달률(종단 지표).

배우가 표정으로 의도한 감정이 STAGE의 최종 음성에서 판별되는 비율을 추정한다.
  클립마다 의도 감정 e, STAGE 태그 t(E5 확률 질량 태깅, 빈 태그는 기본 감정 '중립')가 있을 때
  P(최종 음성이 e로 판별 | 태그 t) = 태그 t로 만든 음성에 대한 판별 분포(E3e, 대사형 평가 문장 3회 합성)
  → 클립 평균 = 종단 전달률
비교: 글 기반 추정(E7: 두 문장 모두 '중립'으로 추정)과, 태그가 모두 맞은 경우(상한 = 음성 단계의 판별률).
판별 분포는 기본으로 자동 SER(emotion2vec)이고, --human 을 주면 청취 평가(trials_b1.csv)의 응답 분포를 쓴다(청취 평가가 있는 조건만).

실행: .venv/bin/python experiments/E7_input_methods/scripts/face_to_voice.py [--human]
출력: experiments/E7_input_methods/results/face_to_voice.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
E = ["happy", "sad", "angry", "surprise", "fear", "neutral"]
KO = {"행복": "happy", "슬픔": "sad", "분노": "angry", "놀람": "surprise", "두려움": "fear", "중립": "neutral"}
RAV = {"Happy": "happy", "Sad": "sad", "Angry": "angry", "Disgust": "angry", "Surprise": "surprise", "Fear": "fear", "Neutral": "neutral"}
VOICES = {"D": "edge-tts D", "ODP100": "OpenAI + STAGE 운율", "OI": "OpenAI 지시문", "QI": "Qwen 학습형 지시", "QDP100": "Qwen + STAGE 운율", "QI2": "Qwen 지시 v2", "QF": "최종 STAGE(Qwen v2 + 감정별 강도)"}


def confusion(human=False):
    if human:
        t = pd.read_csv(ROOT / "data" / ("listening_qwen" if "--qwen" in sys.argv else "listening_main") / "results" / "trials_b1.csv")
        t = t[(t.kind == "test") & (t.excluded == 0)]
        return {c: {e: t[(t.cond == c) & (t.target == e)].resp.value_counts(normalize=True).to_dict() for e in E}
                for c in t.cond.unique()}
    s = pd.read_csv(ROOT / "experiments" / "E3_emotional-speech" / "E3e_dialogue" / "results" / "per_file.csv")
    return {c: {e: s[(s.cond == c) & (s.emotion == e)].e2v_pred9.value_counts(normalize=True).to_dict() for e in E}
            for c in VOICES if (s.cond == c).any()}


def main(human=False):
    conf = confusion(human)
    rows = []
    for clf, f in (("CNN", "test_per_clip_cnn.csv"), ("HSEmotion", "test_per_clip_mtl.csv")):
        d = pd.read_csv(ROOT / "experiments" / "E5_improvements" / "results" / f)
        intent = d.emotion.map(RAV)
        tag = d["tag_T2_mass_tuned"].map(KO).fillna("neutral")
        for c, C in conf.items():
            rows.append(dict(face_model=clf, voice=VOICES.get(c, c), judge="human" if human else "SER",
                             face_to_voice=np.mean([C[t].get(e, 0) for t, e in zip(tag, intent)]),
                             text_to_voice=np.mean([C["neutral"].get(e, 0) for e in intent]),
                             ceiling_correct_tag=np.mean([C[e].get(e, 0) for e in intent])))
    r = pd.DataFrame(rows)
    r["share_of_ceiling"] = r.face_to_voice / r.ceiling_correct_tag
    out = ROOT / "experiments" / "E7_input_methods" / "results" / ("face_to_voice_human.csv" if human else "face_to_voice.csv")
    r.to_csv(out, index=False, float_format="%.4f")
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main("--human" in sys.argv)
