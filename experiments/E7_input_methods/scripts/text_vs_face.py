"""E7 감정 입력 방식 비교: 글에서 자동 추정(LLM) 대 얼굴(STAGE 태깅).

질문: 문장의 감정을 자동으로 정할 때, 대본 글만 보는 방식과 창작자의 표정을 보는 방식은 각각 언제 의도한 감정을 맞히는가.
글 기반 추정은 gpt-4o-mini(temperature 0)에게 대사 글만 주고 6감정(행복·슬픔·분노·놀람·두려움·중립) 중 하나를 고르게 한다.

세트
  A. 연출 상황(같은 대사, 다른 감정)
     A1 RAVDESS: 배우들이 두 문장("Kids are talking by the door", "Dogs are sitting by the door")을 여러 감정으로 연기한 영상.
         평가 배우 20명(05–24) 1,040클립. 얼굴 태깅 결과는 E5(results/test_per_clip_*.csv, 확률 질량 태깅 T2)를 그대로 쓴다.
         글 기반 추정은 문장마다 답이 하나이므로, 그 답이 클립의 의도 감정과 같은 비율을 센다(혐오는 분노로 합침, E5와 같음).
     A2 E3e 대사형 문장 8개: 문장마다 6감정을 모두 의도한다고 보고, 글 기반 추정의 정답률을 센다(구조상 최대 1/6).
  B. 글에 감정이 드러나는 대사 30개(감정마다 5개, 직접 작성): 글 기반 추정이 잘 맞는 경우를 함께 보인다(공정성 확인).
키는 저장소 루트 .env에서 읽고 출력하지 않는다. 결과는 results/에 남긴다(재실행 시 API 다시 부르지 않음).

실행: .venv/bin/python experiments/E7_input_methods/scripts/text_vs_face.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parents[1]
RES = HERE / "results"
RES.mkdir(parents=True, exist_ok=True)
E5 = ROOT / "experiments" / "E5_improvements" / "results"
E3E = ROOT / "experiments" / "E3_emotional-speech" / "E3e_dialogue" / "results"
EMOS = ["happy", "sad", "angry", "surprise", "fear", "neutral"]
RAV_SENT = {"01": "Kids are talking by the door.", "02": "Dogs are sitting by the door."}
RAV_EMO = {"Happy": "happy", "Sad": "sad", "Angry": "angry", "Disgust": "angry", "Surprise": "surprise", "Fear": "fear",
           "Neutral": "neutral"}
EMOTIONAL_LINES = {
    "happy": ["드디어 합격했어, 너무 기뻐.", "오늘 정말 최고의 하루였어.", "선물 고마워, 진짜 마음에 들어.", "우리 팀이 이겼어.",
              "네가 와 줘서 정말 행복해."],
    "sad": ["할머니가 어젯밤에 돌아가셨어.", "결국 우리는 헤어지기로 했어.", "아무도 내 생일을 기억하지 못했어.",
            "그 강아지는 다시 돌아오지 않았어.", "너무 외롭고 마음이 아파."],
    "angry": ["몇 번을 말해야 알아듣겠어.", "내 물건에 손대지 말라고 했지.", "이건 정말 참을 수가 없어.", "왜 약속을 또 어긴 거야.",
              "당장 여기서 나가."],
    "surprise": ["네가 어떻게 여기 있어.", "세상에, 이게 정말 다 네 거야.", "벌써 다 끝났다고.", "이렇게 큰 줄은 몰랐어.",
                 "말도 안 돼, 진짜 당첨됐어."],
    "fear": ["누가 문 앞에 서 있는 것 같아, 무서워.", "제발 나 혼자 두고 가지 마.", "어둠 속에서 뭔가 움직였어.",
             "심장이 너무 빨리 뛰어, 겁나.", "저 소리 들려, 누가 따라오고 있어."],
    "neutral": ["회의는 세 시에 2층에서 합니다.", "이 버스는 시청을 지나갑니다.", "서류는 책상 위에 두었습니다.",
                "다음 주 월요일은 휴일입니다.", "물은 하루에 두 번 주면 됩니다."],
}
PROMPT = ("You read one line from a script. Based on the text alone, which emotion is the line most likely meant to be "
          "spoken with? Choose exactly one of: happy, sad, angry, surprise, fear, neutral. Answer with JSON "
          '{{"emotion": "..."}}.\nLine: "{s}"')


def load_key():
    for line in (ROOT / ".env").read_text().splitlines():
        m = re.match(r"^OPENAI_API_KEY=(.+)$", line.strip())
        if m:
            return m.group(1).strip()
    raise RuntimeError("OPENAI_API_KEY not in .env")


def guesses(lines):
    cache_f = RES / "text_guesses.json"
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    todo = [s for s in lines if s not in cache]
    if todo:
        from openai import OpenAI
        client = OpenAI(api_key=load_key())
        for s in todo:
            r = client.chat.completions.create(model="gpt-4o-mini", temperature=0, response_format={"type": "json_object"},
                                               messages=[{"role": "user", "content": PROMPT.format(s=s)}])
            e = json.loads(r.choices[0].message.content).get("emotion", "").strip().lower()
            cache[s] = e if e in EMOS else "other"
        cache_f.write_text(json.dumps(cache, ensure_ascii=False, indent=1))
    return cache


def main():
    e3e = json.loads((E3E / "sentences.json").read_text())
    e3e_test = [v for k, v in sorted(e3e.items()) if k.startswith("T")]
    emo_lines = [s for v in EMOTIONAL_LINES.values() for s in v]
    G = guesses(list(RAV_SENT.values()) + e3e_test + emo_lines)
    rows = []

    # A1 RAVDESS: 같은 클립에서 글 기반 대 얼굴
    for clf, f in (("CNN", "test_per_clip_cnn.csv"), ("HSEmotion", "test_per_clip_mtl.csv")):
        d = pd.read_csv(E5 / f)
        d["target"] = d.emotion.map(RAV_EMO)
        d["stmt"] = d["clip"].str.split("-").str[4]
        d["text_guess"] = d.stmt.map(lambda x: G[RAV_SENT[x]])
        d["text_ok"] = (d.text_guess == d.target).astype(int)
        face = d["tagcorr_T2_mass_tuned"].astype(int)
        rows.append(dict(set="A1 RAVDESS 같은 문장·다른 감정 (1,040클립)", method=f"얼굴 태깅({clf}, 확률 질량)", acc=face.mean(), n=len(d)))
        if clf == "CNN":
            rows.append(dict(set="A1 RAVDESS 같은 문장·다른 감정 (1,040클립)", method="글 기반 추정(LLM)", acc=d.text_ok.mean(), n=len(d)))
            rows.append(dict(set="A1 RAVDESS 같은 문장·다른 감정 (1,040클립)", method="참고: 항상 '분노'(최다 감정)",
                             acc=(d.target == "angry").mean(), n=len(d)))
            per = d.groupby("target").agg(face=("tagcorr_T2_mass_tuned", "mean"), text=("text_ok", "mean")).round(3)
            per.to_csv(RES / "ravdess_by_emotion.csv")
    # A2 E3e 대사형 문장: 문장마다 6감정을 모두 의도
    a2 = [int(G[s] == e) for s in e3e_test for e in EMOS]
    rows.append(dict(set="A2 대사형 문장 8개 × 6감정 (48칸)", method="글 기반 추정(LLM)", acc=sum(a2) / len(a2), n=len(a2)))
    # B 글에 감정이 드러나는 대사
    b = [int(G[s] == e) for e, ss in EMOTIONAL_LINES.items() for s in ss]
    rows.append(dict(set="B 글에 감정이 드러나는 대사 (30개)", method="글 기반 추정(LLM)", acc=sum(b) / len(b), n=len(b)))
    out = pd.DataFrame(rows)
    out.to_csv(RES / "summary.csv", index=False, float_format="%.4f")
    print(out.assign(acc=lambda x: (x.acc * 100).round(1)).to_string(index=False))
    print("RAVDESS 문장별 LLM 답:", {v: G[v] for v in RAV_SENT.values()})
    print("대사형 문장 LLM 답:", {s: G[s] for s in e3e_test})
    print("감정 대사 오답:", [(s, G[s], e) for e, ss in EMOTIONAL_LINES.items() for s in ss if G[s] != e])
    print(pd.read_csv(RES / "ravdess_by_emotion.csv").to_string(index=False))


if __name__ == "__main__":
    main()
