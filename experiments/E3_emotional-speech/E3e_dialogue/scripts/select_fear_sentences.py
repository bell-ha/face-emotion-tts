"""E3e 보강: 두려움으로도 연기할 수 있는 대사형 문장 2개를 골라 평가 문장 T07·T08을 바꾼다(2026-12-23).

이유: 판정 모델이 처음 고른 10문장 모두에 두려움 연기 자연스러움 1점을 주어, 두려움이 문장 때문에 불리했다.
교체 규칙(음성 결과를 보지 않고 정함):
  빠질 문장 = 처음 평점(sentence_ratings.csv)에서 연기 자연스러움 평균이 가장 낮은 평가 문장 2개(T07, T08; 둘 다 2.50)
  새 후보   = 아래 FEAR_CANDIDATES(직접 작성)를 select_sentences.py와 같은 프롬프트로 평가
  선택      = 글자 수 6–25, 글만 봤을 때 가장 높은 감정 확률 ≤ 0.40, 두려움 자연스러움 ≥ 3 중 평균 자연스러움이 높은 순 2개
결과: results/fear_ratings.csv, results/sentences.json 갱신(빠진 문장은 R07·R08로 남기고 분석에서 제외)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import select_sentences as S  # noqa: E402

FEAR_CANDIDATES = [
    "누가 밖에 서 있어.",
    "그 소리 또 들렸어.",
    "아직 아무도 안 돌아왔어.",
    "문이 열려 있었어.",
    "전화가 계속 울려.",
    "뒤에 누가 따라오고 있어.",
    "방금 불이 꺼졌어.",
    "그 사람이 내 이름을 불렀어.",
    "창문이 조금 열려 있네.",
    "엘리베이터가 멈췄어.",
    "발소리가 점점 가까워져.",
    "오늘 밤은 여기서 자야 해.",
]


def main():
    out = S.RES / "fear_ratings.csv"
    if out.exists():
        df = pd.read_csv(out)
    else:
        from openai import OpenAI
        S.CANDIDATES = FEAR_CANDIDATES
        df = S.rate(OpenAI(api_key=S.load_key()))
        df.to_csv(out, index=False)
    E = S.EMOS
    df["plaus_mean"] = df[[f"plaus_{e}" for e in E]].mean(axis=1).round(2)
    df["text_max"] = df[[f"text_{e}" for e in E]].max(axis=1)
    df["text_top"] = df[[f"text_{e}" for e in E]].idxmax(axis=1).str.replace("text_", "")
    ok = df[df.chars.between(6, 25) & (df.text_max <= 0.40) & (df.plaus_fear >= 3)]
    ok = ok.sort_values(["plaus_mean", "text_max"], ascending=[False, True])
    with pd.option_context("display.width", 200):
        print(df.sort_values("plaus_mean", ascending=False)[["sentence", "plaus_fear", "plaus_mean", "text_max", "text_top"]].to_string(index=False))
    pick = list(ok.sentence.iloc[:2])
    assert len(pick) == 2, "후보 부족"
    sj = S.RES / "sentences.json"
    sent = json.loads(sj.read_text())
    if "T07" in sent and "R07" not in sent:
        sent["R07"], sent["R08"] = sent.pop("T07"), sent.pop("T08")
        sent["T09"], sent["T10"] = pick
        sj.write_text(json.dumps(sent, ensure_ascii=False, indent=1))
    print(json.dumps(sent, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
