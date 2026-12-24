"""template.html에 design.json(정답 없음)을 넣어 data/listening_main/index.html을 만든다."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "data" / "listening_main"
import sys
design = json.loads((D / "design.json").read_text())
key = json.loads((D / "key.json").read_text())
if "--full" in sys.argv:              # 전체 구성(라틴 방격 4조건 + 짝 비교 + 이어폰·주의 확인)
    pass
elif "--latin" in sys.argv:           # 간단판 s1: 라틴 방격 4조건 48문항, 감정 고르기만
    design.update(version="s1", simple=True, practice=[], attention=[], pairs=[], headphone_answers=[])
else:                                 # 기본 s2(2026-12-23): 참가자 6명 규모 → 주 가설에 집중
    # 모든 참가자가 48칸(8문장 × 6감정)을 지시문(OI)과 STAGE(ODP100) 두 버전으로 모두 듣는다(96문항).
    # 같은 칸의 두 버전은 10문항 이상 떨어뜨리고, 칸마다 어느 버전이 먼저 나올지는 무작위(페이지에서 처리).
    items = sorted(n for n, k in key.items() if k["kind"] == "test" and k["cond"] in ("OI", "ODP100"))
    cells = sorted({(key[n]["sid"], key[n]["emotion"]) for n in items})
    cell_of = {n: cells.index((key[n]["sid"], key[n]["emotion"])) for n in items}
    assert len(items) == 96 and all(sum(1 for n in items if cell_of[n] == c) == 2 for c in range(48))
    design.update(version="s2", simple=True, practice=[], attention=[], pairs=[], headphone_answers=[],
                  paired_cells={n: cell_of[n] for n in items})
js = json.dumps(design, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
t = (ROOT / "experiments" / "E6_listening" / "page" / "template.html").read_text()
(D / "index.html").write_text(t.replace("{{DESIGN}}", js))
print("written", D / "index.html")
