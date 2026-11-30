"""E4 11-30 측정(latency_parallel.py) 요약.

출력(results/run_2026-11-30_parallel/):
  summary.csv      단계·조건별 n, 평균, SD, 중앙값, p95, 최소, 최대
  paired.csv       다문장 /tts: 병렬(P) 대 순차(S) 짝 비교(같은 반복의 차이, Wilcoxon 부호순위)
  summary.json     위 둘과 실패·재시도 수
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import os
D = Path(__file__).resolve().parents[1] / "results" / os.getenv("E4_SUBDIR", "run_2026-11-30_parallel")


def stats(x):
    x = pd.Series(x).dropna().astype(float)
    return {"n": len(x), "mean": x.mean(), "sd": x.std(ddof=1), "median": x.median(),
            "p95": x.quantile(0.95), "min": x.min(), "max": x.max()}


def main():
    rows = []
    fast = pd.read_csv(D / "raw_fast.csv")
    for st, g in fast.groupby("stage", sort=False):
        rows.append({"group": "HTTP 왕복", "item": st, "unit": "ms", **stats(g.ms)})
    syn = pd.read_csv(D / "raw_synth_sentence.csv")
    syn = syn[syn.status == 200]
    for L, g in syn.groupby("length", sort=False):
        name = f"문장 하나-{L}({int(g.chars.iloc[0])}자 등)"
        for col, item, unit in [("network_ms", "edge-tts 네트워크", "ms"), ("dsp_ms", "DSP(PSOLA)", "ms"),
                                ("export_ms", "MP3 내보내기", "ms"), ("client_ms", "/tts 왕복(클라이언트)", "ms"),
                                ("audio_sec", "음성 길이", "s")]:
            rows.append({"group": name, "item": item, "unit": unit, **stats(g[col])})
    multi = pd.read_csv(D / "raw_multi_sentence.csv")
    multi = multi[multi.status == 200]
    for (cond, n), g in multi.groupby(["cond", "n_sent"], sort=False):
        name = f"다문장-{cond}-{n}문장"
        for col, item, unit in [("client_ms", "종단 간 왕복(클라이언트)", "ms"),
                                ("synth_wall_ms", "합성 구간(벽시계)", "ms"),
                                ("network_ms_sum", "edge-tts 네트워크 합계", "ms"),
                                ("dsp_ms_sum", "DSP 합계", "ms"), ("merge_export_ms", "병합·MP3 내보내기", "ms"),
                                ("audio_sec", "음성 길이", "s")]:
            rows.append({"group": name, "item": item, "unit": unit, **stats(g[col])})
        rtf = g.client_ms / 1000 / g.audio_sec
        rows.append({"group": name, "item": "RTF(왕복/음성 길이)", "unit": "-", **stats(rtf)})
    seg = pd.read_csv(D / "raw_presynth_segments.csv")
    seg = seg[seg.status == 200]
    rows.append({"group": "미리 합성", "item": "/tts_segment 왕복(문장 하나, 캐시 미스)", "unit": "ms",
                 **stats(seg.loc[seg.cache == "0/1", "client_ms"])})
    summ = pd.DataFrame(rows)
    summ.to_csv(D / "summary.csv", index=False, float_format="%.3f")

    pair = []
    m = multi[multi.cond.isin(["P", "S"])].pivot_table(index=["n_sent", "rep"], columns="cond", values="client_ms")
    for n, g in m.groupby(level=0):
        d = g.S - g.P
        res = {"n_sent": n, "n": len(g), "P_median": g.P.median(), "S_median": g.S.median(),
               "diff_median": d.median(), "ratio_median": (g.P / g.S).median()}
        if n > 1:
            w = wilcoxon(g.S, g.P)
            res.update({"wilcoxon_W": w.statistic, "p": w.pvalue})
        pair.append(res)
    pair = pd.DataFrame(pair)
    pair.to_csv(D / "paired.csv", index=False, float_format="%.4g")

    env = json.loads((D / "env.json").read_text())
    out = {"paired": pair.to_dict(orient="records"), "failures": env.get("failures"),
           "cache_presynth_all": multi[multi.cond == "presynth_all"].cache.value_counts().to_dict(),
           "cache_presynth_but_last": multi[multi.cond == "presynth_but_last"].cache.value_counts().to_dict(),
           "non200": int((pd.read_csv(D / "raw_multi_sentence.csv").status != 200).sum())}
    (D / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float))
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(summ[["group", "item", "n", "mean", "median", "p95"]].round(1).to_string(index=False))
        print(pair.round(3).to_string(index=False))
        print(json.dumps({k: v for k, v in out.items() if k != "paired"}, ensure_ascii=False))


if __name__ == "__main__":
    np.random.seed(42)
    main()
