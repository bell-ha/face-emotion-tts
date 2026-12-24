"""E3e 측정·분석: 대사형 새 문장에서 E3c·E3d와 같은 지표를 잰다(wav2vec2-ER은 사람 음성 타당성 점검에서 부적합 → 제외).

측정(파일마다): 음향 특징, 주 SER(emotion2vec_plus_large, 9→6감정), 화자 유사도(같은 run·문장의 중립과 ECAPA 코사인;
  edge는 B, OpenAI는 ON), SQUIM 추정 MOS(비매칭 참조 E3 audio/B/S05_neutral.wav).
분석: 조건별 정확도와 2단계 부트스트랩 CI(문장 → 반복, 4,000회), 감정별 재현율, 중립 제외 5감정 정확도,
  항목(문장×감정) 단위 Wilcoxon 짝 비교(ODP100 대 OI 등), 화자 유사도(중립 제외), MOS(전체).
연습 문장(P01·P02)은 분석에서 뺀다.

실행: ../../../.venv/bin/python scripts/measure_e3e.py   → results/per_file.csv, summary.csv, recall_by_emotion.csv, paired.csv
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402

RES = HERE / "results"
BIG = C.PROJ / "data" / "E3e_audio"
NMR = C.AUDIO / "B" / "S05_neutral.wav"
SENT = json.loads((RES / "sentences.json").read_text())
TEST = [k for k in SENT if k.startswith("T")]
CONDS = {"B": "edge", "C": "edge", "D": "edge", "DP": "edge", "ON": "openai", "OI": "openai", "ODP100": "openai", "ODP050": "openai"}
REF = {"edge": "B", "openai": "ON", "qwen": "QN"}
if (BIG / "run1" / "QN").exists():      # Qwen3-TTS(감정 학습형) 비교 조건이 있으면 함께 잰다
    CONDS.update({"QN": "qwen", "QI": "qwen", "QDP100": "qwen"})
if (BIG / "run1" / "QI2").exists():     # 최종 STAGE 음성화(Qwen 지시 v2)와 조율판 높낮이 조절
    CONDS.update({"QI2": "qwen", "QDPt": "qwen"})
if (BIG / "run1" / "QF").exists():      # 최종 STAGE: Qwen 지시 v2 + 감정별 강도 조절
    CONDS["QF"] = "qwen"
rng = np.random.default_rng(42)


def manifest():
    rows = []
    for rd in sorted(BIG.glob("run*")):
        r = int(rd.name[3:])
        for cond, eng in CONDS.items():
            for sid in TEST:
                for emo in C.EMOS:
                    f = rd / cond / (f"{sid}_neutral.wav" if cond in ("B", "ON", "QN") else f"{sid}_{emo}.wav")
                    rows.append(dict(run=r, engine=eng, cond=cond, sid=sid, emotion=emo, path=str(f)))
    return pd.DataFrame(rows)


def measure(m):
    out_f = RES / "per_file.csv"
    prev = pd.read_csv(out_f) if out_f.exists() else None
    done = set(prev.path) if prev is not None else set()
    emb = {}

    def E(p):
        p = str(p)
        if p not in emb:
            emb[p] = C.spk_embed(p)
        return emb[p]

    out = []
    todo = m.drop_duplicates("path")
    todo = todo[~todo.path.isin(done)]
    for i, r in enumerate(todo.itertuples(index=False)):
        text = SENT[r.sid]
        d = {"path": r.path}
        a = C.acoustic_features(r.path, text)
        d.update({x: a[x] for x in ("f0_mean_hz", "f0_sd_st", "int_mean_db", "rate_syl_per_s", "dur_s", "hf_ratio_db")})
        s = C.ser_emotion2vec(r.path)
        d["e2v_pred9"], d["e2v_pred6"] = s["pred9"], s["pred6"]
        d.update(C.squim(r.path, NMR))
        ref = BIG / f"run{r.run}" / REF[r.engine] / f"{r.sid}_neutral.wav"
        d["spk_cos_own"] = float(E(r.path) @ E(ref))
        out.append(d)
        if i % 50 == 0:
            print(f"  {i}/{len(todo)}", flush=True)
    meas = pd.DataFrame(out)
    if prev is not None:
        keep = [c for c in prev.columns if c not in ("run", "engine", "cond", "sid", "emotion", "correct")]
        meas = pd.concat([prev[keep].drop_duplicates("path"), meas], ignore_index=True)
    pf = m.merge(meas, on="path", how="left")
    pf["correct"] = (pf.e2v_pred9 == pf.emotion).astype(int)
    pf.to_csv(out_f, index=False)
    return pf


def two_stage_ci(g, n=10000):
    by = {s: x for s, x in g.groupby("sid")}
    sids = list(by)
    vals = []
    for _ in range(n):
        parts = []
        for s in rng.choice(sids, len(sids)):
            x = by[s]
            runs = x.run.unique()
            for rr in rng.choice(runs, len(runs)):
                parts.append(x[x.run == rr].correct.to_numpy())
        vals.append(np.concatenate(parts).mean())
    return np.percentile(vals, [2.5, 97.5])


def analyze(pf):
    rows, rec = [], []
    for cond, g in pf.groupby("cond", sort=False):
        lo, hi = (np.nan, np.nan) if cond in ("B", "ON", "QN") else two_stage_ci(g, 4000)
        nn = g[g.emotion != "neutral"]
        rows.append(dict(engine=CONDS[cond], cond=cond, runs=g.run.nunique(), acc=g.correct.mean(), ci_lo=lo, ci_hi=hi,
                         acc_nonneutral5=nn.correct.mean(), spk_cos_nonneutral=nn.spk_cos_own.mean(),
                         squim_mos=g.squim_mos.mean(), f0_mean_hz=g.f0_mean_hz.mean()))
        for emo, ge in g.groupby("emotion"):
            rec.append(dict(cond=cond, emotion=emo, recall=ge.correct.mean(), n=len(ge), f0_mean_hz=ge.f0_mean_hz.mean()))
    summ = pd.DataFrame(rows)
    summ.to_csv(RES / "summary.csv", index=False, float_format="%.4f")
    recall = pd.DataFrame(rec)
    recall.to_csv(RES / "recall_by_emotion.csv", index=False, float_format="%.4f")
    items = pf.groupby(["cond", "sid", "emotion"]).correct.mean()
    pair = []
    pairs = [("ODP100", "OI"), ("ODP100", "DP"), ("DP", "D"), ("OI", "D"), ("ODP050", "OI")]
    if "QI" in CONDS:
        pairs += [("QDP100", "QI"), ("QI", "OI"), ("ODP100", "QI")]
    if "QI2" in CONDS:
        pairs += [("QI2", "QI"), ("QI2", "QDPt"), ("QI2", "OI")]
    if "QF" in CONDS:
        pairs += [("QF", "QI2"), ("QF", "OI")]
    for a, b in pairs:
        x, y = items[a], items[b]
        x, y = x.align(y, join="inner")
        diff = x - y
        try:
            p = wilcoxon(x, y).pvalue
        except ValueError:
            p = np.nan
        pair.append(dict(a=a, b=b, n_items=len(x), mean_a=x.mean(), mean_b=y.mean(), diff=diff.mean(),
                         n_pos=int((diff > 0).sum()), n_neg=int((diff < 0).sum()), wilcoxon_p=p))
    pair = pd.DataFrame(pair)
    pair.to_csv(RES / "paired.csv", index=False, float_format="%.4g")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summ.round(3).to_string(index=False))
        print(recall.pivot(index="cond", columns="emotion", values="recall").round(2).to_string())
        print(recall.pivot(index="cond", columns="emotion", values="f0_mean_hz").round(0).to_string())
        print(pair.round(4).to_string(index=False))


if __name__ == "__main__":
    m = manifest()
    missing = [p for p in m.path if not Path(p).exists()]
    assert not missing, f"missing audio: {len(missing)} e.g. {missing[:2]}"
    analyze(measure(m))
