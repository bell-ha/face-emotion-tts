"""E6 청취 평가 f1판(최종 STAGE 확인, 2026-12-24): Qwen3-TTS 한 목소리(Sohee), 약 7분.

1부(감정 고르기, 24문항): 최종 STAGE 음성 = 감정별 경로 적용
    행복·분노·두려움 → 학습형 감정 지시(QI), 슬픔·놀람·중립 → 중립 + 운율 처리(QDP100)
    (경로는 자동 SER의 문장 교차검증으로 정함, E3e README) / 문장 T02·T04·T06·T10 × 6감정
2부(두 음성 비교, 24쌍): 같은 문장·감정의 QI와 QDP100 중 "어느 쪽이 더 ○○하게 들리나요?"
    / 문장 T01·T03·T05·T09 × 6감정 (1부와 다른 문장), A/B 순서 무작위
1부를 먼저 하여, 감정 이름을 보며 듣는 2부가 1부 판별에 영향을 주지 않게 했다.
음성은 build_qwen.py가 만든 data/listening_qwen/a/q###.mp3를 그대로 쓴다(정답은 key.json).
실행: .venv/bin/python experiments/E6_listening/scripts/build_final.py → data/listening_qwen/final.html
"""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "data" / "listening_qwen"
key = json.loads((D / "key.json").read_text())
EMOS = ["happy", "sad", "angry", "surprise", "fear", "neutral"]
ROUTE = {"happy": "QI", "angry": "QI", "fear": "QI", "sad": "QDP100", "surprise": "QDP100", "neutral": "QDP100"}
SET1, SET2 = ["T02", "T04", "T06", "T10"], ["T01", "T03", "T05", "T09"]
name = {(k["cond"], k["sid"], k["emotion"]): n for n, k in key.items()}
b1 = [name[(ROUTE[e], s, e)] for s in SET1 for e in EMOS]
pairs = [dict(tag="QI_vs_QDP100", emo=e, a=name[("QI", s, e)], b=name[("QDP100", s, e)]) for s in SET2 for e in EMOS]
design = dict(version="f1", simple=True, lists=[], practice=[], attention=[], attention_answer={}, headphone_answers=[],
              emotions=EMOS, b1_items=b1, pairs=pairs, pair_q2=False, route=None)
(D / "design_final.json").write_text(json.dumps(dict(design, route=ROUTE, set1=SET1, set2=SET2), ensure_ascii=False, indent=1))
js = json.dumps(design, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
t = (ROOT / "experiments" / "E6_listening" / "page" / "template.html").read_text()
(D / "final.html").write_text(t.replace("{{DESIGN}}", js))
print("b1", len(b1), "pairs", len(pairs), "files used", len(set(b1) | {p["a"] for p in pairs} | {p["b"] for p in pairs}))
