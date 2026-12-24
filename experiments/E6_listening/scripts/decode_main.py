"""청취 평가 결과 코드(STAGE2-…) 풀기 → trials_b1.csv(감정 고르기), trials_b2.csv(짝 비교), participants.csv
codes.txt에 받은 코드를 붙여 넣는다(줄바꿈이 끼어 있어도 됨). 정답·조건은 data/listening_main/key.json에서 읽는다.

실행: .venv/bin/python experiments/E6_listening/scripts/decode_main.py codes.txt [제외할 별명 ...]
제외 표시(excluded=1, 분석에서 뺌; 사전에 정한 기준):
  - 별명이 인자로 준 이름(정답을 아는 진행자 등)
  - 이어폰 확인 6개 중 5개 미만 정답
  - 주의 확인 2개 중 하나라도 틀림
  - 1부에서 한 감정을 80% 넘게 고름
"""
from __future__ import annotations

import base64
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
# 판본별 자료 폴더: m1·s1·s2 = OpenAI 판(listening_main), q1 = Qwen 판(listening_qwen)
DIRS = {"m1": "listening_main", "s1": "listening_main", "s2": "listening_main", "q1": "listening_qwen", "f1": "listening_qwen", "f2": "listening_final", "f3": "listening_final"}
DATA = ROOT / "data" / "listening_main"
KEY = DES = None


def load_version(v):
    global DATA, KEY, DES
    DATA = ROOT / "data" / DIRS[v]
    KEY = json.loads((DATA / "key.json").read_text())
    DES = json.loads((DATA / "design.json").read_text())
E = dict(h="happy", s="sad", a="angry", u="surprise", f="fear", n="neutral")


def main(path, exclude):
    text = re.sub(r"\s+", "", Path(path).read_text())
    b1, b2, parts = [], [], []
    for n, chunk in enumerate([c for c in text.split("STAGE2-") if c], start=1):
        chunk += "=" * (-len(chunk) % 4)
        f = base64.b64decode(chunk).decode().split("|")
        v, nick, native, start, end, lst, hashl, dev, att, eo, hp, survey, t1, t2 = f[:14]
        assert v in DIRS, f"코드 {n}: 버전 {v}"
        if KEY is None or DATA.name != DIRS[v]:
            assert not b1 or DATA.name == DIRS[v], "한 파일에 서로 다른 판본(OpenAI·Qwen)의 코드를 섞지 마세요"
            load_version(v)   # s1 = 간단판(감정 고르기만, 이어폰·주의 확인 없음)
        pid = f"P{n:02d}" + (f"_{nick}" if nick else "")
        hp_ok = int(hp.split("-")[1]) if v == "m1" else None
        rows = []
        for t in filter(None, t1.split(",")):
            head, plays, ds, flag = t.split(".")
            name, resp = head[:-1], E[head[-1]]
            k = KEY[name]
            target = DES["attention_answer"].get(name, k["emotion"])
            rows.append(dict(participant=pid, list=lst, pos=len(rows) + 1, id=name, kind=k["kind"], cond=k["cond"], sid=k["sid"],
                             target=target, resp=resp, correct=int(resp == target), plays=int(plays), rt_s=int(ds) / 10,
                             end_by={"e": "ended", "t": "timeupdate"}.get(flag[0], "none"), mid_play=int(flag[1]),
                             load_errors=int(flag[2:] or 0)))
        attn_ok = all(r["correct"] for r in rows if r["kind"] == "attention")
        top = Counter(r["resp"] for r in rows if r["kind"] == "test").most_common(1)[0][1] / max(1, sum(r["kind"] == "test" for r in rows))
        reasons = [x for x, bad in (("listed", nick in exclude), ("headphone", hp_ok is not None and hp_ok < 5), ("attention", not attn_ok),
                                    ("one_answer", top > 0.8)) if bad]
        for r in rows:
            r["excluded"] = int(bool(reasons))
        b1 += rows
        for j, t in enumerate(filter(None, t2.split(","))):
            ids, qq, pp, ds = t.split(".")
            first, second = ids[:4], ids[4:]
            kf, ks = KEY[first], KEY[second]
            b2.append(dict(participant=pid, pos=j + 1, emotion=kf["emotion"], sid=kf["sid"], first=kf["cond"], second=ks["cond"],
                           more_emotional=(kf if qq[0] == "a" else ks)["cond"], more_natural=None if qq[1] == "x" else (kf if qq[1] == "a" else ks)["cond"],
                           plays_first=int(pp.split("-")[0]), plays_second=int(pp.split("-")[1]), rt_s=int(ds) / 10, excluded=int(bool(reasons))))
        parts.append(dict(participant=pid, nick=nick, native=native, list=lst, list_from_link=hashl, device=dev, attempt=att,
                          button_order=eo, headphone_ok=hp_ok, attention_ok=int(attn_ok), top_answer_share=round(top, 2),
                          age=survey[:1], music=survey[1:2], playback=survey[2:3], start=start, end=end,
                          excluded=int(bool(reasons)), reasons=";".join(reasons)))
    out = DATA / "results"
    out.mkdir(exist_ok=True)
    for name, rows in (("trials_b1.csv", b1), ("trials_b2.csv", b2), ("participants.csv", parts)):
        if not rows:            # 간단판에는 짝 비교가 없다
            continue
        with open(out / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    keep = [r for r in b1 if not r["excluded"] and r["kind"] == "test"]
    print(f"참여자 {len(parts)}명, 제외 {sum(p['excluded'] for p in parts)}명 → {out}")
    for cond in ("OI", "ODP100", "DP", "D", "QI", "QDP100", "QI2", "QDPt", "QF"):
        a = [r for r in keep if r["cond"] == cond]
        a5 = [r for r in a if r["target"] != "neutral"]
        if a:
            print(f"  {cond:7s} 전체 {sum(r['correct'] for r in a)}/{len(a)} ({sum(r['correct'] for r in a) / len(a):.0%})"
                  f" | 중립 제외 {sum(r['correct'] for r in a5)}/{len(a5)} ({sum(r['correct'] for r in a5) / max(1, len(a5)):.0%})")
    for tag, (x, y) in (("STAGE 대 지시문", ("ODP100", "OI")), ("강도 1 대 0.5", ("ODP100", "ODP050")),
                        ("Qwen 학습형 대 높낮이", ("QI", "QDP100")), ("최종(Qwen v2) 대 조율 높낮이", ("QI2", "QDPt")),
                        ("최종 STAGE(Qwen+강도) 대 Qwen만", ("QF", "QI2"))):
        p = [r for r in b2 if not r["excluded"] and {r["first"], r["second"]} == {x, y}]
        if p and not any(r["more_natural"] for r in p):   # f2: 질문 하나("어느 쪽이 더 자연스럽게 ○○하게")
            print(f"  {tag}: 더 자연스럽게 그 감정으로 들림 {x} {sum(r['more_emotional'] == x for r in p)}/{len(p)}")
        elif p:
            print(f"  {tag}: 더 감정적 {x} {sum(r['more_emotional'] == x for r in p)}/{len(p)}, "
                  f"더 자연스러움 {x} {sum(r['more_natural'] == x for r in p)}/{len(p)}")


if __name__ == "__main__":
    main(sys.argv[1], set(sys.argv[2:]))
