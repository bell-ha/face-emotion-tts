"""E3d 분석: OpenAI 경로(ON/OI/OIR, run1–3)와 E3c edge 경로(B/C/D/DP, run1–5)를 같은 지표로 비교.

지표
  main_acc   : 주 SER(emotion2vec, 9클래스 argmax → 6감정) 정확도, 6감정 전체 (우연 1/6)
  ind_acc4   : 독립 SER(wav2vec2-ER) 4감정(행복·슬픔·분노·중립) 정확도 (우연 1/4)
  ind_nonneu : 독립 SER 의 중립 외 3감정 재현율 평균(우연 1/4 기준과 비교)
  spk_cos_own: 같은 run·문장의 중립 음성과의 화자 유사도 (edge: B, OpenAI: ON)
  squim_mos  : 추정 MOS
CI: 2단계 부트스트랩(문장 8개 재표집 → 각 문장 안에서 run 재표집), 10,000회 (E3c 의 보수적 CI 와 같은 방식)
짝 비교: 항목(문장×감정) 48개마다 run 평균 정답률을 구해 OI·OIR 대 D 를 Wilcoxon 부호순위로.

실행: ../../../.venv/bin/python scripts/analyze_e3d.py
출력: results/summary.csv, results/recall_by_emotion.csv, results/paired.csv, results/summary.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

HERE = Path(__file__).resolve().parents[1]
RES = HERE / "results"
E3C = HERE.parent / "E3c_robustness" / "results" / "per_file_a.csv"
FOUR = ["happy", "sad", "angry", "neutral"]
rng = np.random.default_rng(42)


def load():
    a = pd.read_csv(E3C)
    a = a[a.run.isin([1, 2, 3, 4, 5])].assign(engine="edge")
    b = pd.read_csv(RES / "per_file.csv").assign(engine="openai")
    cols = ["engine", "run", "cond", "sid", "emotion", "correct9", "w2v_pred", "w2v_correct", "spk_cos_own", "squim_mos"]
    return pd.concat([a[cols], b[cols]], ignore_index=True)


def two_stage_ci(df, col, n=10000):
    sids = df.sid.unique()
    by = {s: g for s, g in df.groupby("sid")}
    vals = []
    for _ in range(n):
        parts = []
        for s in rng.choice(sids, len(sids)):
            g = by[s]
            runs = g.run.unique()
            pick = rng.choice(runs, len(runs))
            parts.append(pd.concat([g[g.run == r] for r in pick])[col].to_numpy())
        vals.append(np.concatenate(parts).mean())
    return np.percentile(vals, [2.5, 97.5])


def main():
    d = load()
    rows, rec = [], []
    for (eng, cond), g in d.groupby(["engine", "cond"], sort=False):
        g4 = g[g.emotion.isin(FOUR)]
        gn = g[g.emotion.isin(["happy", "sad", "angry"])]
        lo, hi = two_stage_ci(g, "correct9", 2000)
        lo4, hi4 = two_stage_ci(g4, "w2v_correct", 2000)
        k4, n4 = int(g4.w2v_correct.sum()), len(g4)
        kn, nn = int(gn.w2v_correct.sum()), len(gn)
        rows.append(dict(
            engine=eng, cond=cond, runs=g.run.nunique(),
            main_acc=g.correct9.mean(), main_ci_lo=lo, main_ci_hi=hi,
            main_runs=";".join(f"{x:.3f}" for x in g.groupby("run").correct9.mean()),
            ind_acc4=g4.w2v_correct.mean(), ind_ci_lo=lo4, ind_ci_hi=hi4,
            ind_p_binom_pooled=binomtest(k4, n4, 0.25, alternative="greater").pvalue,
            ind_nonneu=gn.w2v_correct.mean(),
            ind_p_nonneu_pooled=binomtest(kn, nn, 0.25, alternative="greater").pvalue,
            ind_neutral_pred_share=(g.w2v_pred == "neutral").mean(),
            spk_cos_own=g.spk_cos_own.mean(), squim_mos=g.squim_mos.mean()))
        for emo, ge in g.groupby("emotion"):
            rec.append(dict(engine=eng, cond=cond, emotion=emo, main_recall=ge.correct9.mean(),
                            ind_recall=ge.w2v_correct.mean() if emo in FOUR else np.nan, n=len(ge)))
    summ = pd.DataFrame(rows)
    summ.to_csv(RES / "summary.csv", index=False, float_format="%.4f")
    recall = pd.DataFrame(rec)
    recall.to_csv(RES / "recall_by_emotion.csv", index=False, float_format="%.4f")

    items = d.groupby(["engine", "cond", "sid", "emotion"])[["correct9", "w2v_correct"]].mean().reset_index()
    piv = {c: items[items.cond == c].set_index(["sid", "emotion"]) for c in ("D", "OI", "OIR", "C", "DP", "ODP100", "ODP050")}
    pair = []
    for a, b in (("OI", "D"), ("OIR", "D"), ("OIR", "OI"), ("ODP100", "DP"), ("ODP100", "OI"), ("ODP100", "D")):
        for col, emos in (("correct9", None), ("w2v_correct", FOUR)):
            x, y = piv[a][col], piv[b][col]
            if emos:
                x, y = x[x.index.get_level_values(1).isin(emos)], y[y.index.get_level_values(1).isin(emos)]
            x, y = x.align(y, join="inner")
            diff = (x - y)
            try:
                p = wilcoxon(x, y, zero_method="wilcox").pvalue
            except ValueError:
                p = np.nan
            pair.append(dict(a=a, b=b, metric=col, n_items=len(x), mean_a=x.mean(), mean_b=y.mean(),
                             diff=diff.mean(), n_pos=int((diff > 0).sum()), n_neg=int((diff < 0).sum()), wilcoxon_p=p))
    pair = pd.DataFrame(pair)
    pair.to_csv(RES / "paired.csv", index=False, float_format="%.4g")
    (RES / "summary.json").write_text(json.dumps(
        {"summary": summ.to_dict(orient="records"), "paired": pair.to_dict(orient="records")},
        ensure_ascii=False, indent=2, default=float))
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(summ.drop(columns=["main_runs"]).round(3).to_string(index=False))
        print(recall.pivot_table(index=["engine", "cond"], columns="emotion", values=["main_recall", "ind_recall"]).round(2))
        print(pair.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
