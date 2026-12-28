"""전달률 재분석(심사 대응): 무작위 태그 하한, 정규화 값, 최선 태그, 배우·청취자·문항 재표집 신뢰구간.
또 청취 판별률의 교차 재표집 CI, 태그 규칙 STAGE 대 확률 평균 McNemar, 배우별 태그 정확도 순위."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[3]
E = ["happy", "sad", "angry", "surprise", "fear", "neutral"]
KO = {"행복": "happy", "슬픔": "sad", "분노": "angry", "놀람": "surprise", "두려움": "fear", "중립": "neutral"}
RAV = {"Happy": "happy", "Sad": "sad", "Angry": "angry", "Disgust": "angry", "Surprise": "surprise", "Fear": "fear", "Neutral": "neutral"}
rng = np.random.default_rng(42)

t = pd.read_csv(ROOT / "data/listening_final/results/trials_b1.csv")
t = t[(t.kind == "test") & (t.excluded == 0)].reset_index(drop=True)

def conf_of(tt):
    M = np.zeros((6, 6))
    for _, r in tt.iterrows():
        M[E.index(r.target), E.index(r.resp)] += 1
    with np.errstate(invalid="ignore"):
        return np.nan_to_num(M / M.sum(1, keepdims=True))

def rates(tags, intents, C):
    face = C[tags, intents].mean()
    ceil = C[intents, intents].mean()
    floor = C[:, intents].mean(0).mean()          # 태그를 6감정에서 무작위로
    best = C[:, intents].max(0).mean()            # 감정마다 청취자에게 가장 잘 들리는 태그
    return face, ceil, floor, best

out = {}
for clf, f in (("CNN", "test_per_clip_cnn.csv"), ("HSEmotion", "test_per_clip_mtl.csv")):
    d = pd.read_csv(ROOT / "experiments/E5_improvements/results" / f)
    intents = d.emotion.map(RAV).map(E.index).values
    tags = d["tag_T2_mass_tuned"].map(KO).fillna("neutral").map(E.index).values
    actors = d.actor.values
    C = conf_of(t)
    face, ceil, floor, best = rates(tags, intents, C)
    bs = []
    ua = np.unique(actors); ul = t.participant.unique(); ui = t.id.unique()
    for _ in range(2000):
        a = rng.choice(ua, len(ua)); idx = np.concatenate([np.where(actors == x)[0] for x in a])
        L = rng.choice(ul, len(ul)); I = set(rng.choice(ui, len(ui)))
        tt = pd.concat([t[(t.participant == l)] for l in L]); tt = pd.concat([tt[tt.id == i] for i in rng.choice(ui, len(ui))])
        Cb = conf_of(tt)
        fb, cb, flb, _ = rates(tags[idx], intents[idx], Cb)
        bs.append((fb, cb, (fb - flb) / (cb - flb) if cb > flb else np.nan))
    bs = np.array(bs)
    ci = lambda k: np.nanpercentile(bs[:, k], [2.5, 97.5])
    out[clf] = dict(face=face, ceil=ceil, floor=floor, best=best, share=face / ceil,
                    norm=(face - floor) / (ceil - floor), face_ci=ci(0), ceil_ci=ci(1), norm_ci=ci(2))
    # 태그 규칙 STAGE 대 확률 평균
    a2 = d["tagcorr_T2_mass_tuned"].astype(str) == "True"; a1 = d["tagcorr_T1_mass(w=1)"].astype(str) == "True"
    b, c = int((a2 & ~a1).sum()), int((~a2 & a1).sum())
    out[clf]["mcnemar_T2_vs_T1"] = (b, c, binomtest(b, b + c, 0.5).pvalue if b + c else 1.0)
    acc_by_actor = d.groupby("actor").apply(lambda g: (g["tagcorr_T2_mass_tuned"].astype(str) == "True").mean())
    out[clf]["actor11_rank"] = (int((acc_by_actor > acc_by_actor.loc[11]).sum()) + 1, len(acc_by_actor), acc_by_actor.loc[11], acc_by_actor.median())

# 청취 판별률: 청취자·문항 교차 재표집
acc = t.correct.mean(); ul = t.participant.unique(); ui = t.id.unique(); bb = []
for _ in range(2000):
    L = rng.choice(ul, len(ul)); I = rng.choice(ui, len(ui))
    tt = pd.concat([t[t.participant == l] for l in L]); tt = pd.concat([tt[tt.id == i] for i in I])
    bb.append(tt.correct.mean())
print("listening acc", round(acc, 4), "cross-boot CI", np.round(np.percentile(bb, [2.5, 97.5]), 4))
for k, v in out.items():
    print(k, {a: (np.round(b, 4) if not isinstance(b, tuple) else b) for a, b in v.items()})
