"""청취 평가 분석: decode_main.py가 만든 trials_b1.csv로 원고에 넣을 수치를 만든다.

  - 조건별 판별률(전체, 중립 제외 5감정), 각성·정서가 일치(Russell 순환 모형)
  - 감정별 재현율, 혼동행렬(목표 × 응답)
  - 같은 음성 파일에 대한 사람 응답과 자동 SER(emotion2vec, E3e run1) 판정의 일치
  - 주 가설(ODP100 > OI, 중립 제외): 참가자가 4명 이상이면 참가자 단위 부호검정과 Wilcoxon,
    10명 이상이면 혼합효과 로지스틱(statsmodels BinomialBayesMixedGLM, 참가자·문장 무선효과)도 함께
실행: .venv/bin/python experiments/E6_listening/scripts/analyze_main.py [--include-excluded]
  --include-excluded: 제외 표시된 참가자(예: 정답을 아는 진행자)도 넣는다(예비 확인용, 원고 최종본에는 쓰지 않음)
출력: data/listening_main/results/analysis.json, confusion.csv (그리고 화면 요약)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

ROOT = Path(__file__).resolve().parents[3]
_D = "listening_qwen" if "--qwen" in sys.argv else "listening_main"
OUT = ROOT / "data" / _D / "results"
KEY = json.loads((ROOT / "data" / _D / "key.json").read_text())
SER = ROOT / "experiments" / "E3_emotional-speech" / "E3e_dialogue" / "results" / "per_file.csv"
VA = {"happy": (1, 1), "angry": (-1, 1), "fear": (-1, 1), "surprise": (0, 1), "sad": (-1, -1), "neutral": (0, 0)}
CONDS = ["OI", "ODP100", "DP", "D", "QI", "QDP100"]
EMOS = ["happy", "sad", "angry", "surprise", "fear", "neutral"]


def main(include_excluded=False):
    t = pd.read_csv(OUT / "trials_b1.csv")
    t = t[t.kind == "test"]
    if not include_excluded:
        t = t[t.excluded == 0]
    n_part = t.participant.nunique()
    res = {"participants": n_part, "include_excluded": include_excluded, "cond": {}}
    t5 = t[t.target != "neutral"].copy()
    t5["ar_ok"] = [VA[a][1] == VA[b][1] for a, b in zip(t5.target, t5.resp)]
    t5["va_ok"] = [VA[a][0] == VA[b][0] for a, b in zip(t5.target, t5.resp)]
    for c in [c for c in CONDS if (t.cond == c).any()]:
        g, g5 = t[t.cond == c], t5[t5.cond == c]
        res["cond"][c] = dict(n=len(g), acc=g.correct.mean(), acc5=g5.correct.mean(), arousal=g5.ar_ok.mean(), valence=g5.va_ok.mean())
    res["overall"] = dict(acc=t.correct.mean(), acc5=t5.correct.mean(), arousal=t5.ar_ok.mean(), valence=t5.va_ok.mean())
    res["recall_by_emotion"] = t.groupby("target").correct.mean().to_dict()
    res["recall_cond_emotion"] = {c: t[t.cond == c].groupby("target").correct.mean().to_dict() for c in res["cond"]}
    pd.crosstab(t.target, t.resp).reindex(index=EMOS, columns=EMOS, fill_value=0).to_csv(OUT / "confusion.csv")
    # 사람 대 자동 SER (같은 파일)
    s = pd.read_csv(SER)
    s = s[s.run == 1][["cond", "sid", "emotion", "e2v_pred9"]]
    m = t.merge(s, left_on=["cond", "sid", "target"], right_on=["cond", "sid", "emotion"], how="left")
    res["human_ser"] = dict(same_label=float((m.resp == m.e2v_pred9).mean()), ser_acc_same_items=float((m.e2v_pred9 == m.target).mean()),
                            human_acc_same_items=float(m.correct.mean()))
    # 주 가설
    A, Bc = ("QDP100", "QI") if "QI" in res["cond"] else ("ODP100", "OI")   # (운율 처리, 비교 방식)
    pp = t5[t5.cond.isin([A, Bc])].groupby(["participant", "cond"]).correct.mean().unstack()
    res["primary"] = {"comparison": f"{A} vs {Bc}", "per_participant_diff_mean": float((pp[A] - pp[Bc]).mean()), "n_participants": int(len(pp))}
    if len(pp) >= 4:
        d = pp[A] - pp[Bc]
        pos, neg = int((d > 0).sum()), int((d < 0).sum())
        res["primary"].update(sign_pos=pos, sign_neg=neg, sign_p_two_sided=binomtest(pos, pos + neg, 0.5).pvalue
                              if pos + neg else None, wilcoxon_p_two_sided=wilcoxon(pp[A], pp[Bc]).pvalue
                              if (d != 0).any() else None)
    if n_part >= 10:
        from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
        x = t5[t5.cond.isin([A, Bc])].copy()
        x["stage"] = (x.cond == A).astype(int)
        md = BinomialBayesMixedGLM.from_formula("correct ~ stage + C(target)", {"p": "0 + C(participant)", "s": "0 + C(sid)"}, x)
        fit = md.fit_vb()
        i = list(fit.model.exog_names).index("stage")
        res["primary"]["glmm_stage_logodds"] = float(fit.fe_mean[i])
        res["primary"]["glmm_stage_sd"] = float(fit.fe_sd[i])
    (OUT / "analysis.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    print(f"참가자 {n_part}명{' (제외 대상 포함)' if include_excluded else ''}")
    for c in res["cond"]:
        r = res["cond"][c]
        print(f"  {c:7s} 전체 {r['acc']:.0%}  중립 제외 {r['acc5']:.0%}  각성 {r['arousal']:.0%}  정서가 {r['valence']:.0%}  (n={r['n']})")
    o = res["overall"]
    print(f"  전체    {o['acc']:.0%}  중립 제외 {o['acc5']:.0%}  각성 {o['arousal']:.0%}  정서가 {o['valence']:.0%}")
    print("  감정별:", {k: f"{v:.0%}" for k, v in res["recall_by_emotion"].items()})
    print("  사람 대 SER:", {k: f"{v:.0%}" for k, v in res["human_ser"].items()})
    print("  주 가설:", res["primary"])


if __name__ == "__main__":
    main("--include-excluded" in sys.argv)   # Qwen 판은 --qwen
