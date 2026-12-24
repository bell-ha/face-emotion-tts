"""E3d 측정: E3c 와 같은 함수(scripts/common.py)로 음향 특징, SER 2종, 화자 유사도, SQUIM 을 잰다.

화자 유사도 spk_cos_own = 같은 run·문장의 ON(중립 프리셋) 음성과의 ECAPA 코사인 (E3c 의 spk_cos_own 과 같은 정의)
SQUIM-MOS 비매칭 참조는 E3·E3c 와 같이 audio/B/S05_neutral.wav.

실행: ../../../.venv/bin/python scripts/measure_e3d.py   → results/per_file.csv
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "scripts"))
import common as C  # noqa: E402

RES = HERE / "results"
BIG = C.PROJ / "data" / "E3d_audio"
NMR = C.AUDIO / "B" / "S05_neutral.wav"


def manifest():
    rows = []
    for r in sorted(int(p.name[3:]) for p in BIG.glob("run*")):
        for cond in ("ON", "OI", "OIR", "ODP100", "ODP050"):
            for sid in C.TEST:
                for emo in C.EMOS:
                    f = BIG / f"run{r}" / cond / (f"{sid}_neutral.wav" if cond == "ON" else f"{sid}_{emo}.wav")
                    rows.append(dict(run=r, cond=cond, sid=sid, emotion=emo, path=str(f)))
    return pd.DataFrame(rows)


def main():
    m = manifest()
    missing = [p for p in m.path if not Path(p).exists()]
    assert not missing, f"missing audio: {len(missing)}"
    emb = {}

    def E(p):
        p = str(p)
        if p not in emb:
            emb[p] = C.spk_embed(p)
        return emb[p]

    prev = pd.read_csv(RES / "per_file.csv") if (RES / "per_file.csv").exists() else None
    done = set(prev.path) if prev is not None else set()
    out = []
    uniq = m.drop_duplicates("path")
    uniq = uniq[~uniq.path.isin(done)]          # 이미 잰 파일은 건너뜀(조건 추가 시)
    for i, r in enumerate(uniq.itertuples(index=False)):
        text = C.SENTENCES[r.sid]
        d = {"path": r.path}
        a = C.acoustic_features(r.path, text)
        d.update({x: a[x] for x in ("f0_mean_hz", "f0_sd_st", "int_mean_db", "rate_syl_per_s", "dur_s", "hf_ratio_db")})
        s = C.ser_emotion2vec(r.path)
        d["e2v_pred9"], d["e2v_pred6"] = s["pred9"], s["pred6"]
        for k, v in s["raw"].items():
            d[f"e2v_raw_{k}"] = v
        w = C.ser_w2v(r.path)
        d["w2v_pred"] = w["pred"]
        for k, v in w["probs"].items():
            d[f"w2v_{k}"] = v
        d.update(C.squim(r.path, NMR))
        d["spk_cos_own"] = float(E(r.path) @ E(BIG / f"run{r.run}" / "ON" / f"{r.sid}_neutral.wav"))
        out.append(d)
        if i % 40 == 0:
            print(f"  {i}/{len(uniq)}", flush=True)
    meas = pd.DataFrame(out)
    if prev is not None:
        keep = [c for c in prev.columns if c not in ("run", "cond", "sid", "emotion", "correct9", "correct6", "w2v_correct")]
        meas = pd.concat([prev[keep].drop_duplicates("path"), meas], ignore_index=True)
    pf = m.merge(meas, on="path", how="left")
    pf["correct9"] = (pf.e2v_pred9 == pf.emotion).astype(int)
    pf["correct6"] = (pf.e2v_pred6 == pf.emotion).astype(int)
    pf["w2v_correct"] = (pf.w2v_pred == pf.emotion).astype(int)
    pf.to_csv(RES / "per_file.csv", index=False)
    print("saved", len(pf), "rows")


if __name__ == "__main__":
    main()
