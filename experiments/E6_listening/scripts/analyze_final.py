"""E6 f3 청취 평가 분석(원고용 수치). log_final.py를 먼저 실행해 results/를 만든 뒤 실행한다.

출력: data/listening_final/results/summary_final.json, 화면 요약
- 1부: 정답률(우연 1/6 대비 이항검정, 참가자 군집 부트스트랩 95% CI), 감정별 재현율·Hu, 각성·정서가 일치, 같은 음성의 자동 SER과 비교
- 2부: 최종 STAGE(QF) 선택 비율(양측 이항검정), 감정별, 뒤에 들은 쪽 선택 비율
- 종단: 표정 태그(E5) × 사람 판별 분포 → 표정에서 목소리까지의 전달률
실행: .venv/bin/python experiments/E6_listening/scripts/analyze_final.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[3]
R = ROOT / "data" / "listening_final" / "results"
E = ["happy", "sad", "angry", "surprise", "fear", "neutral"]
VA = {"happy": (1, 1), "angry": (-1, 1), "fear": (-1, 1), "surprise": (0, 1), "sad": (-1, -1), "neutral": (0, 0)}
KO = {"행복": "happy", "슬픔": "sad", "분노": "angry", "놀람": "surprise", "두려움": "fear", "중립": "neutral"}
RAV = {"Happy": "happy", "Sad": "sad", "Angry": "angry", "Disgust": "angry", "Surprise": "surprise", "Fear": "fear", "Neutral": "neutral"}
rng = np.random.default_rng(20261224)


def boot_ci(t, n=5000):
    ps = t.participant.unique()
    vals = []
    for _ in range(n):
        s = pd.concat([t[t.participant == p] for p in rng.choice(ps, len(ps))])
        vals.append(s.correct.mean())
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    P = pd.read_csv(R / "participants.csv")
    keep = P[P.excluded == 0].participant
    t = pd.read_csv(R / "trials_b1.csv")
    t = t[(t.kind == "test") & t.participant.isin(keep)].copy()
    p = pd.read_csv(R / "trials_b2.csv")
    p = p[p.participant.isin(keep)].copy()
    t5 = t[t.target != "neutral"]
    out = dict(N=int(len(keep)), n_trials=int(len(t)))
    k = int(t.correct.sum())
    out["acc"] = dict(k=k, n=len(t), acc=k / len(t), ci=boot_ci(t), p_vs_chance=binomtest(k, len(t), 1 / 6, alternative="greater").pvalue,
                      acc5=float(t5.correct.mean()), per_participant=t.groupby("participant").correct.mean().round(3).to_dict())
    rec = {e: float(t[t.target == e].correct.mean()) for e in E}
    hu = {}
    for e in E:
        hit = ((t.target == e) & (t.resp == e)).sum()
        hu[e] = float(hit ** 2 / max(1, (t.target == e).sum() * (t.resp == e).sum()))
    out["recall"], out["hu"] = rec, hu
    out["arousal"] = float(np.mean([VA[a][1] == VA[b][1] for a, b in zip(t5.target, t5.resp)]))
    out["valence"] = float(np.mean([VA[a][0] == VA[b][0] for a, b in zip(t5.target, t5.resp)]))
    t06 = t[t.sid == "T06"]
    out["T06_sad_share"] = float(t06.resp.eq("sad").mean())
    out["by_sentence"] = t.groupby("sid").correct.mean().round(3).to_dict()
    # 같은 음성(run1)의 자동 SER
    s = pd.read_csv(ROOT / "experiments" / "E3_emotional-speech" / "E3e_dialogue" / "results" / "per_file.csv")
    s = s[(s.cond == "QF") & (s.run == 1) & s.sid.isin(t.sid.unique())]
    ser = {(r.sid, r.emotion): r.e2v_pred9 for r in s.itertuples()}
    t["ser"] = [ser.get((a, b)) for a, b in zip(t.sid, t.target)]
    out["ser_same_stimuli"] = dict(acc=float(np.mean([ser[(a, b)] == b for a, b in ser])), n=len(ser),
                                   human_eq_ser=float((t.resp == t.ser).mean()))
    # 2부
    qf = int((p.more_emotional == "QF").sum())
    out["pairs"] = dict(k=qf, n=len(p), share=qf / len(p), p=binomtest(qf, len(p), 0.5).pvalue,
                        by_emotion={e: [int(((p.emotion == e) & (p.more_emotional == "QF")).sum()), int((p.emotion == e).sum())] for e in ("sad", "angry")},
                        later=float(np.mean(p.more_emotional == p.second)))
    # 종단: 표정 태그 × 사람 판별 분포
    C = {e: t[t.target == e].resp.value_counts(normalize=True).to_dict() for e in E}
    Cs = {e: s.groupby("emotion").get_group(e).e2v_pred9.value_counts(normalize=True).to_dict() for e in E}
    out["face_to_voice"] = {}
    for clf, f in (("CNN", "test_per_clip_cnn.csv"), ("HSEmotion", "test_per_clip_mtl.csv")):
        d = pd.read_csv(ROOT / "experiments" / "E5_improvements" / "results" / f)
        intent, tag = d.emotion.map(RAV), d["tag_T2_mass_tuned"].map(KO).fillna("neutral")
        fv = float(np.mean([C[g].get(e, 0) for g, e in zip(tag, intent)]))
        ceil = float(np.mean([C[e].get(e, 0) for e in intent]))
        txt = float(np.mean([C["neutral"].get(e, 0) for e in intent]))
        out["face_to_voice"][clf] = dict(face=fv, ceiling=ceil, share=fv / ceil, text=txt)
    (R / "summary_final.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
