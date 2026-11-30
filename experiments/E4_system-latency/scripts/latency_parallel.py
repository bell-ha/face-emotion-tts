"""E4 재측정(2026-11-30): 문장 병렬 합성과 미리 합성(캐시)의 효과.

app/ 서버에 문장 병렬 합성(FACEVOX_TTS_WORKERS), 합성 캐시, /tts_segment(미리 합성)가 들어간 뒤의 지연을 잰다.
edge-tts는 온라인 서비스라 날짜마다 네트워크 지연이 다르므로(11-19 재측정 참고), 병렬과 순차를 다른 날 결과와
비교하지 않고 같은 시간대에 서버 두 개를 띄워 같은 대본을 번갈아 보낸다(반복마다 순서를 바꿈).

서버 세 개(모두 edge 백엔드, 모드 D, k = 1.0):
  P  병렬 4, 캐시 끔   — 단계별 왕복(HTTP)·문장 하나 합성·다문장 합성
  S  병렬 1, 캐시 끔   — 다문장 합성의 순차 기준(이전 구현과 같은 처리 순서)
  C  병렬 4, 캐시 켬   — 미리 합성 시나리오

1) HTTP 왕복 300회씩: /set_emotion, /emotion/resolve_one(폴백), /set_emotion_probs, /emotion/resolve_one(질량)
   (latency_rerun.py의 run_fast를 그대로 씀, 서버 P)
2) 문장 하나 /tts: 길이 3종 × 30회 (latency_rerun.py의 run_single, 서버 P)
3) 다문장 /tts 1·3·5문장 × 30회, P와 S에 같은 대본을 번갈아(짝 비교)
4) 미리 합성(서버 C): 웹 편집기처럼 문장이 끝날 때마다 /tts_segment로 미리 합성한 뒤 /tts('음성 만들기')
   - all       : 모든 문장을 미리 합성한 뒤 /tts (3·5문장)
   - but_last  : 마지막 문장만 미리 합성되지 않은 채 /tts (문장을 끝내자마자 누른 경우, 3·5문장)
   캐시가 반복 사이에 섞이지 않도록 이 단계의 문장 앞에는 반복마다 다른 번호("12번 장면, ")를 붙인다.
콜드 스타트 1회와 예열 3회(서버별)는 통계에서 뺀다. 시드 42.

실행: .venv/bin/python experiments/E4_system-latency/scripts/latency_parallel.py
      (결과: results/run_2026-11-30_parallel/, 이미 있으면 멈춤)
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "experiments" / "E4_system-latency" / "results" / os.getenv("E4_SUBDIR", "run_2026-11-30_parallel")
os.environ["E4_SUBDIR"] = str(OUT)           # latency_rerun 모듈이 import될 때 OUT을 만들지 않도록 같은 곳을 가리킴
SEED = 42
N_SYN = int(os.getenv("N_SYN", "30"))
MODE, INTENSITY = "D", "1.0"
EMOS = ["행복", "슬픔", "분노", "놀람", "두려움", "중립"]
SERVERS = {"P": (5061, 4, "0"), "S": (5062, 1, "0"), "C": (5063, 4, "1")}   # 이름: (포트, 병렬 수, 캐시)

sys.path.insert(0, str(Path(__file__).parent))
import latency_rerun as LR  # noqa: E402
from latency import SENTENCES  # noqa: E402

FAIL = {"tts_retries": 0}


def base(name):
    return f"http://127.0.0.1:{SERVERS[name][0]}"


def start_server(name):
    port, workers, cache = SERVERS[name]
    with socket.socket() as s:
        assert s.connect_ex(("127.0.0.1", port)) != 0, f"port {port} busy"
    env = dict(os.environ, TTS_BACKEND="edge", FACEVOX_PORT=str(port), FACEVOX_QUIET="1",
               FACEVOX_PROSODY_MODE=MODE, FACEVOX_INTENSITY=INTENSITY,
               FACEVOX_TTS_WORKERS=str(workers), FACEVOX_TTS_CACHE=cache)
    for k in ("OPENAI_API_KEY", "FACEVOX_W_NEUTRAL"):
        env.pop(k, None)
    log = open(OUT / f"server_log_{name}.txt", "w")
    p = subprocess.Popen([sys.executable, "app.py"], cwd=ROOT / "app" / "tts", env=env, stdout=log,
                         stderr=subprocess.STDOUT)
    for _ in range(150):
        try:
            if requests.get(f"http://127.0.0.1:{port}/get_config", timeout=0.5).ok:
                return p
        except Exception:
            pass
        time.sleep(0.2)
    p.kill()
    raise RuntimeError(f"server {name} did not start")


def post(name, path, payload, timeout=120):
    """실패 시 최대 3회 재시도. 반환 (response, client_ms, attempts)."""
    r = dt = None
    for att in range(1, 5):
        t0 = time.perf_counter()
        try:
            r = requests.post(base(name) + path, json=payload, timeout=timeout)
            dt = (time.perf_counter() - t0) * 1000
            if r.ok:
                return r, dt, att
        except Exception:
            r, dt = None, None
        if att < 4:
            FAIL["tts_retries"] += 1
            time.sleep(2)
    return r, dt, att


def row_of(r, dt, att, **extra):
    ok = r is not None and r.ok
    tm = LR.timing_of(r) if ok else {}
    segs = tm.get("segments") or []
    return {**extra, "status": r.status_code if r is not None else -1, "attempts": att, "client_ms": dt,
            "server_ms": tm.get("server_total_ms"), "synth_wall_ms": tm.get("synth_wall_ms"),
            "network_ms_sum": sum(x.get("network_ms", 0) or 0 for x in segs),
            "network_ms_max": max([x.get("network_ms", 0) or 0 for x in segs], default=0),
            "dsp_ms_sum": sum(x.get("dsp_ms", 0) or 0 for x in segs),
            "merge_export_ms": tm.get("merge_export_ms"), "audio_sec": tm.get("audio_sec"),
            "cache": tm.get("cache"), "parallel": tm.get("parallel"), "workers": tm.get("workers"),
            "t_wall": datetime.now().isoformat(timespec="seconds")}


def tagged(sents):
    return " ".join(s + f"<{e}>" for s, e in sents)


def run_multi_paired(rows):
    pool = SENTENCES["medium"]
    for rep in range(N_SYN):
        for n in (1, 3, 5):
            text = tagged([(pool[(rep + j) % 3], EMOS[(rep + j) % 6]) for j in range(n)])
            order = ("P", "S") if rep % 2 == 0 else ("S", "P")
            for k, name in enumerate(order):
                r, dt, att = post(name, "/tts", {"text": text, "emotion": "중립"})
                rows.append(row_of(r, dt, att, cond=name, n_sent=n, rep=rep, order=k))
                print(f"multi {name} n={n} rep{rep:02d} {dt or -1:7.0f} ms att={att}", flush=True)


def run_presynth(rows, rows_seg):
    pool = SENTENCES["medium"]
    uid = 0
    for rep in range(N_SYN):
        for cond in ("all", "but_last"):
            for n in (3, 5):
                sents = []
                for j in range(n):
                    uid += 1
                    sents.append((f"{uid}번 장면, " + pool[(rep + j) % 3], EMOS[(rep + j) % 6]))
                pre = sents if cond == "all" else sents[:-1]
                for j, (s, e) in enumerate(pre):        # 웹 편집기: 태그가 붙는 순간 그 문장만 미리 합성
                    r, dt, att = post("C", "/tts_segment", {"text": s, "emotion": e})
                    tm = LR.timing_of(r) if r is not None and r.ok else {}
                    seg = (tm.get("segments") or [{}])[0]
                    rows_seg.append({"rep": rep, "cond": cond, "n_sent": n, "j": j, "chars": len(s),
                                     "status": r.status_code if r is not None else -1, "attempts": att,
                                     "client_ms": dt, "server_ms": tm.get("server_total_ms"),
                                     "network_ms": seg.get("network_ms"), "cache": tm.get("cache")})
                r, dt, att = post("C", "/tts", {"text": tagged(sents), "emotion": "중립"})
                rows.append(row_of(r, dt, att, cond=f"presynth_{cond}", n_sent=n, rep=rep, order=0))
                print(f"presynth {cond:8s} n={n} rep{rep:02d} {dt or -1:7.0f} ms cache={rows[-1]['cache']}",
                      flush=True)


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def main():
    import pandas as pd
    random.seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "raw_multi_sentence.csv").exists(), "결과 덮어쓰기 금지"
    started = datetime.now().isoformat(timespec="seconds")
    procs = {}
    rows_fast, rows_syn, rows_multi, rows_seg = [], [], [], []
    cold, phase, fast_info, backends = {}, {}, None, {}
    try:
        for name in SERVERS:
            procs[name] = start_server(name)
            backends[name] = requests.get(base(name) + "/debug/backend").json()
            t0 = time.perf_counter()
            r = requests.post(base(name) + "/tts", json={"text": SENTENCES["short"][0], "emotion": "중립"},
                              timeout=60)
            cold[name] = {"client_ms": (time.perf_counter() - t0) * 1000, "status": r.status_code}
            for i in range(3):
                post(name, "/tts", {"text": SENTENCES["short"][1], "emotion": EMOS[i]})
            print(f"server {name} up: {backends[name]} cold {cold[name]}", flush=True)
        LR.BASE = base("P")
        phase["fast"] = datetime.now().isoformat(timespec="seconds")
        fast_info = LR.run_fast(rows_fast)
        phase["single"] = datetime.now().isoformat(timespec="seconds")
        LR.run_single(rows_syn)
        phase["multi"] = datetime.now().isoformat(timespec="seconds")
        run_multi_paired(rows_multi)
        phase["presynth"] = datetime.now().isoformat(timespec="seconds")
        run_presynth(rows_multi, rows_seg)
    finally:
        for p in procs.values():
            p.terminate()
            p.wait(timeout=10)

    pd.DataFrame(rows_fast).to_csv(OUT / "raw_fast.csv", index=False)
    pd.DataFrame(rows_syn).to_csv(OUT / "raw_synth_sentence.csv", index=False)
    pd.DataFrame(rows_multi).to_csv(OUT / "raw_multi_sentence.csv", index=False)
    pd.DataFrame(rows_seg).to_csv(OUT / "raw_presynth_segments.csv", index=False)
    env = {
        "started": started, "finished": datetime.now().isoformat(timespec="seconds"), "phase_start": phase,
        "machine": platform.platform(), "processor": platform.processor(), "python": platform.python_version(),
        "servers": {k: {"port": v[0], "workers": v[1], "cache": v[2] == "1"} for k, v in SERVERS.items()},
        "backend": backends, "prosody_mode": MODE, "intensity": float(INTENSITY), "n_syn": N_SYN,
        "n_fast": LR.N_FAST, "fast_info": fast_info, "cold_first_tts": cold, "seed": SEED,
        "sentences": SENTENCES, "failures": {**FAIL, **{f"rerun_{k}": v for k, v in LR.FAIL.items()}},
        "edge_tts": __import__("edge_tts").__version__,
        "md5": {f: md5(ROOT / "app/tts" / f) for f in ("app.py", "backends.py", "prosody.py")},
        "git_head": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                   text=True).stdout.strip(),
        "note": "edge-tts는 Microsoft 온라인 서비스이므로 network_ms에는 인터넷 왕복과 원격 합성 시간이 함께 포함됨",
    }
    (OUT / "env.json").write_text(json.dumps(env, ensure_ascii=False, indent=2))
    print("saved.", env["failures"])


if __name__ == "__main__":
    main()
