"""E6 f3 청취 평가 기록: 받은 결과 코드를 해석하고 사람별·누적 결과를 data/listening_final/LOG.md에 쓴다.

코드를 받을 때마다 data/listening_final/codes/participants.txt 끝에 붙이고 이 스크립트를 다시 실행한다.
저자 f3 기록은 본 분석에 넣고 저자 제외 결과를 함께 적는다. f2판(다른 음성)은 표 아래에 따로 적는다.
실행: .venv/bin/python experiments/E6_listening/scripts/log_final.py
"""
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "data" / "listening_final"
KO = dict(happy="행복", sad="슬픔", angry="분노", surprise="놀람", fear="두려움", neutral="중립")
E = list(KO)
AUTHORS = {"이종하"}   # 설계를 아는 참가자: 본 분석에 넣되 저자 제외 결과를 함께 보고


def decode(code_file):
    subprocess.run([sys.executable, str(ROOT / "experiments" / "E6_listening" / "scripts" / "decode_main.py"), str(code_file)],
                   check=True, stdout=subprocess.DEVNULL)
    R = D / "results"
    return pd.read_csv(R / "participants.csv"), pd.read_csv(R / "trials_b1.csv"), pd.read_csv(R / "trials_b2.csv")


def per_person(P, t, p):
    rows = []
    for _, r in P.iterrows():
        a, b = t[t.participant == r.participant], p[p.participant == r.participant]
        a5 = a[a.target != "neutral"]
        rec = {KO[e]: f"{int(a[a.target == e].correct.sum())}/{(a.target == e).sum()}" for e in E}
        qf = (b.more_emotional == "QF").sum()
        later = sum((x.more_emotional == x.second) for _, x in b.iterrows())
        mins = (pd.to_datetime(r.end) - pd.to_datetime(r.start)).total_seconds() / 60
        rows.append({"참가자": r.nick, "감정 고르기": f"{int(a.correct.sum())}/{len(a)} ({a.correct.mean():.0%})",
                     "중립 제외": f"{a5.correct.mean():.0%}", **rec,
                     "STAGE 선택(2부)": f"{qf}/{len(b)}", "뒤에 들은 쪽 선택": f"{later}/{len(b)}",
                     "걸린 시간": f"{mins:.1f}분", "제외": "예(" + str(r.reasons) + ")" if r.excluded else ""})
    return pd.DataFrame(rows)


def md(df):
    cols = list(df.columns)
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(str(v) for v in row) + " |" for row in df.values])


def main():
    out = [f"# 청취 평가 기록 (f3, 최종 STAGE)\n\n갱신: {datetime.now():%Y-%m-%d %H:%M}. "
           "1부는 감정 고르기 24문항이고, 우연 수준은 17%입니다. "
           "2부는 슬픔·분노에서 최종 STAGE와 Qwen만을 비교한 8쌍입니다.\n"]
    pf = D / "codes" / "participants.txt"
    if pf.exists() and pf.read_text().strip():
        P, t, p = decode(pf)
        keep = P[P.excluded == 0].participant
        t, p = t[t.participant.isin(keep)], p[p.participant.isin(keep)]
        out.append(f"## 사람별 결과 (참가자 {len(P)}명, 분석 포함 {len(keep)}명)\n\n" + md(per_person(P, t[t.kind == 'test'], p)) + "\n")
        a = t[t.kind == "test"]
        a5 = a[a.target != "neutral"]
        acc = pd.DataFrame([{"감정": KO[e], "맞힘": f"{int(a[a.target == e].correct.sum())}/{(a.target == e).sum()}",
                             "비율": f"{a[a.target == e].correct.mean():.0%}",
                             "가장 많이 고른 답": KO.get(a[a.target == e].resp.mode().iat[0], "-") if (a.target == e).any() else "-"} for e in E])
        qf, n = int((p.more_emotional == "QF").sum()), len(p)
        pv = binomtest(qf, n, 0.5).pvalue if n else float("nan")
        sent = a.groupby("sid").correct.mean()
        sad_bias = a[a.sid == "T06"].resp.eq("sad").mean() if (a.sid == "T06").any() else float("nan")
        conf = pd.crosstab(a.target.map(KO), a.resp.map(KO)).reindex(index=[KO[e] for e in E], columns=[KO[e] for e in E], fill_value=0)
        conf.insert(0, "정답＼응답", conf.index)
        na = ~a.participant.str.endswith(tuple("_" + x for x in AUTHORS))
        npb = ~p.participant.str.endswith(tuple("_" + x for x in AUTHORS))
        qf_na, n_na = int((p[npb].more_emotional == "QF").sum()), int(npb.sum())
        later = sum((x.more_emotional == x.second) for _, x in p.iterrows())
        out += ["## 누적 결과\n",
                f"- 감정 고르기: {int(a.correct.sum())}/{len(a)} ({a.correct.mean():.1%}), 중립 제외 {a5.correct.mean():.1%}",
                f"- 2부에서 최종 STAGE를 고른 비율: {qf}/{n} ({qf / max(n, 1):.0%}), 이항검정 p = {pv:.3f} (탐색적)",
                f"  - 슬픔 {int(((p.emotion == 'sad') & (p.more_emotional == 'QF')).sum())}/{(p.emotion == 'sad').sum()}, "
                f"분노 {int(((p.emotion == 'angry') & (p.more_emotional == 'QF')).sum())}/{(p.emotion == 'angry').sum()}",
                f"- 2부에서 뒤에 들은 쪽을 고른 비율: {later}/{n} ({later / max(n, 1):.0%}) — 순서 경향 점검",
                "- 문장별 정답률: " + ", ".join(f"{s} {v:.0%}" for s, v in sent.items()),
                f"- 글의 감정 단서: T06 '오늘이 마지막 날이야.'(글만 보면 슬픔 0.40)에서 '슬픔'을 고른 비율은 {sad_bias:.0%}입니다. 감정이 고르게 나오면 17%여야 합니다.\n",
                "### 감정별 정답률\n", md(acc) + "\n", "### 혼동 행렬 (행 = 정답, 열 = 응답)\n", md(conf) + "\n"]
    else:
        out.append("아직 받은 참가자 코드가 없습니다.\n")
    for tag, label in (("f2", "f2판 (행복 0.6, 슬픔 0.3, 분노 0.6, 2부 12쌍)"),):
        R = D / f"results_{tag}_author"
        if R.exists():
            P, t, p = (pd.read_csv(R / f) for f in ("participants.csv", "trials_b1.csv", "trials_b2.csv"))
            a = t[t.kind == "test"]
            conf = pd.crosstab(a.target.map(KO), a.resp.map(KO)).reindex(index=[KO[e] for e in E], columns=[KO[e] for e in E], fill_value=0)
            conf.insert(0, "정답＼응답", conf.index)
            b2 = ", ".join(f"{KO[e]} {int(((p.emotion == e) & (p.more_emotional == 'QF')).sum())}/{(p.emotion == e).sum()}" for e in E if (p.emotion == e).any())
            out += [f"## 이전 음성 {label} — 본 분석 제외\n", md(per_person(P, a, p)) + "\n",
                    f"- 2부 감정별 STAGE 선택: {b2}\n", md(conf) + "\n"]
    out.append("## 음성 변경 경위\n\n"
               "- f2판(행복 0.6, 슬픔 0.3, 분노 0.6): 감정 고르기 7/24(29%)였습니다. 행복 4개 가운데 3개를 놀람으로 들었고, 2부에서는 Qwen만을 8/12로 골랐습니다. 그래서 강도를 낮추고 행복은 0으로 했습니다.\n"
               "- f3판부터 본 분석에 넣습니다.\n")
    (D / "LOG.md").write_text("\n".join(out))
    print((D / "LOG.md").read_text())


if __name__ == "__main__":
    main()
