"""E3e 문장 선정: 대사처럼 자연스럽지만 어휘만으로는 감정이 정해지지 않는 문장을 고른다.

배경: E3·E3c·E3d의 평가 문장("창문 밖으로 하얀 자동차 한 대가 지나갔어요" 등)은 어휘에 감정이 없지만
대사로는 어색하고, 감정 운율 설계(D-psola, 강도 k)를 정할 때 이미 참고되었다. 그래서 청취 평가용으로
(1) 실제 대본의 대사처럼 들리고 (2) 여섯 감정 어느 쪽으로도 연기할 수 있으며 (3) 글만 보고는 특정 감정이
떠오르지 않는 새 문장을 고른다. 이 문장들은 어떤 튜닝에도 쓰지 않는다.

판정: gpt-4o-mini(temperature 0)에게 문장마다 두 가지를 묻는다.
  plaus_*: 이 대사를 그 감정으로 연기하는 장면이 자연스러운 정도(1–5)
  text_*:  장면 정보 없이 글만 읽었을 때 떠오르는 감정 확률(합 1)
선정 규칙
  v1(사전에 정함): 모든 감정의 plaus ≥ 3, text 최댓값이 작은 순으로 10개.
      → 2026-12-23 실행 결과 통과 0개. 판정 모델이 거의 모든 문장에서 두려움(평균 1.1)과 분노(1.5)를 1–2점으로 매겼다.
  v2(v1 실패 뒤, 음성은 보지 않고 문장 평점만 보고 정함): 글자 수 6–25, text 최댓값 ≤ 0.40(글만으로는 쏠림이 적음),
      평점 파싱 실패 제외. plaus 평균이 높은 순으로 고르되, 글만 보고 떠오르는 감정(text_top)이 같은 문장은 최대 2개(10개가 안 되면 다음 순위로 채움).
      → 10개 중 plaus 평균 상위 8개는 평가용(T01–T08), 나머지 2개는 연습용(P01–P02).
키는 저장소 루트 .env의 OPENAI_API_KEY에서 읽고 출력하지 않는다.

실행: ../../../.venv/bin/python scripts/select_sentences.py → results/sentence_ratings.csv, results/sentences.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402

RES = HERE / "results"
RES.mkdir(parents=True, exist_ok=True)
EMOS = C.EMOS  # happy, sad, angry, surprise, fear, neutral

CANDIDATES = [
    "너 결국 여기까지 왔구나.",
    "이제 다 끝났어.",
    "문 좀 열어 봐.",
    "그 사람이 다시 돌아왔대.",
    "오늘이 마지막 날이야.",
    "내가 직접 봤다니까.",
    "전화가 또 왔어.",
    "우리 이제 그만 가자.",
    "결과가 방금 나왔어요.",
    "그 편지 아직 가지고 있어.",
    "엄마가 지금 오신대.",
    "불이 갑자기 꺼졌어요.",
    "내일 아침에 다시 올게.",
    "생각보다 훨씬 크네요.",
    "아무도 안 왔어.",
    "그게 바로 너였구나.",
    "이번에는 내 차례야.",
    "시험이 다음 주로 바뀌었어.",
    "그 노래가 또 나오네.",
    "벌써 열두 시가 넘었어.",
    "그 집은 아직 그대로더라.",
    "지금 누가 문을 두드렸어.",
    "버스가 방금 떠났어요.",
    "선생님이 너를 찾으셔.",
    "이 길로 쭉 가면 돼.",
    "네 이름이 거기 적혀 있었어.",
    "내가 말했잖아.",
    "그 상자 열어 봤어.",
    "사장님이 오늘 오신다고 했어요.",
    "그 얘기는 처음 들어.",
]

SYS = ("You help design a listening test for emotional speech synthesis in Korean. "
       "Answer only with JSON.")
PROMPT = """다음은 한국어 대본의 대사 한 줄이다: "{s}"

1) 이 대사를 아래 각 감정으로 연기하는 장면이 얼마나 자연스러운지 1–5로 매겨라(5 = 아주 자연스러움).
2) 장면이나 말투 정보 없이 글만 읽었을 때 독자가 떠올릴 감정의 확률을 매겨라(합 1).
감정: happy, sad, angry, surprise, fear, neutral
형식: {{"plaus": {{"happy": n, ...}}, "text": {{"happy": p, ...}}}}"""


def load_key():
    for line in (C.PROJ / ".env").read_text().splitlines():
        m = re.match(r"^OPENAI_API_KEY=(.+)$", line.strip())
        if m:
            return m.group(1).strip()
    raise RuntimeError("OPENAI_API_KEY not in .env")


def rate(client):
    rows = []
    for i, s in enumerate(CANDIDATES):
        r = client.chat.completions.create(
            model="gpt-4o-mini", temperature=0, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": SYS}, {"role": "user", "content": PROMPT.format(s=s)}])
        d = json.loads(r.choices[0].message.content)
        t = {e: float(d["text"].get(e, 0)) for e in EMOS}
        z = sum(t.values()) or 1.0
        row = {"cand": i + 1, "sentence": s, "chars": len(re.sub(r"[^가-힣]", "", s))}
        row.update({f"plaus_{e}": int(d["plaus"].get(e, 0)) for e in EMOS})
        row.update({f"text_{e}": round(t[e] / z, 3) for e in EMOS})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    f = RES / "sentence_ratings.csv"
    if f.exists():                      # 평점은 한 번만 받는다(재실행 시 비용·변동 없음)
        df = pd.read_csv(f)[["cand", "sentence", "chars"] + [f"{a}_{e}" for a in ("plaus", "text") for e in EMOS]]
    else:
        from openai import OpenAI
        df = rate(OpenAI(api_key=load_key()))
    df["plaus_min"] = df[[f"plaus_{e}" for e in EMOS]].min(axis=1)
    df["text_max"] = df[[f"text_{e}" for e in EMOS]].max(axis=1)
    df["text_top"] = df[[f"text_{e}" for e in EMOS]].idxmax(axis=1).str.replace("text_", "")
    df.to_csv(RES / "sentence_ratings.csv", index=False)
    df["plaus_mean"] = df[[f"plaus_{e}" for e in EMOS]].mean(axis=1).round(2)
    ok = df[(df.plaus_min >= 1) & df.chars.between(6, 25) & (df.text_max <= 0.40)]
    ok = ok.sort_values(["plaus_mean", "text_max"], ascending=[False, True])
    picked, per_top = [], {}
    for r in ok.itertuples():
        if per_top.get(r.text_top, 0) < 2:
            picked.append(r.Index); per_top[r.text_top] = per_top.get(r.text_top, 0) + 1
        if len(picked) == 10:
            break
    for r in ok.itertuples():           # 제한 때문에 10개가 안 되면 다음 순위로 채운다
        if len(picked) == 10:
            break
        if r.Index not in picked:
            picked.append(r.Index)
    pick = df.loc[picked].sort_values("plaus_mean", ascending=False)
    out = {f"T{j + 1:02d}": s for j, s in enumerate(pick.sentence.iloc[:8])}
    out.update({f"P{j + 1:02d}": s for j, s in enumerate(pick.sentence.iloc[8:10])})
    (RES / "sentences.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(pick[["cand", "sentence", "chars", "plaus_mean", "text_max", "text_top"]].to_string(index=False))
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("eligible:", len(ok))


if __name__ == "__main__":
    main()
