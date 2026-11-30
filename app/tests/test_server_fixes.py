"""서버 검토 수정 사항: 동시성, 파서, 분류기 혼재, 입력 검증, 폴백 만료, 오류 분류, 병렬 합성·캐시,
/tts_segment, resolve_one 확장, /face/*. 실제 edge-tts 네트워크 호출은 하지 않는다(모두 mock)."""
import io
import json
import sys
import threading
import time
import types
import wave

import numpy as np
import pytest

import backends
from backends import SynthResult, TTSNetworkError

LABELS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]


def onehotish(label, p=0.7):
    rest = (1.0 - p) / 6
    return [p if lab == label else rest for lab in LABELS]


def const_wav(value, sec=0.2, sr=24000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(np.full(int(sec * sr), value, np.int16).tobytes())
    return buf.getvalue()


def read_wav(data):
    with wave.open(io.BytesIO(data)) as w:
        return w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), np.int16)


@pytest.fixture()
def client(fresh):
    return fresh.app.test_client()


@pytest.fixture()
def synth(fresh, monkeypatch):
    """BACKEND.synthesize mock: 호출 기록, 선택적 지연/실패."""
    calls, lock = [], threading.Lock()
    ctl = types.SimpleNamespace(calls=calls, delay=lambda text: 0.0, fail=lambda text, n: None,
                                value=lambda text: 1000, active=0, max_active=0)

    def fake(text, emotion, intensity=None, mode=None):
        with lock:
            calls.append((text, emotion, intensity, mode))
            n = sum(1 for c in calls if c[0] == text)
            ctl.active += 1
            ctl.max_active = max(ctl.max_active, ctl.active)
        try:
            time.sleep(ctl.delay(text))
            err = ctl.fail(text, n)
            if err is not None:
                raise err
            return SynthResult(const_wav(ctl.value(text)), "wav", {"network_ms": 1.0, "total_ms": 1.0}, {})
        finally:
            with lock:
                ctl.active -= 1

    monkeypatch.setattr(fresh.BACKEND, "synthesize", fake)
    return ctl


# ───────────────────────────── 1. 동시성 ─────────────────────────────
def test_concurrent_append_and_resolve_no_errors(fresh, client):
    for k in range(18000):
        fresh.PROB_HISTORY.append((k * 200, k * 200 + 200, 6, tuple(LABELS), [1 / 7] * 7, "cnn"))
    stop, errs = threading.Event(), []

    def writer():
        c2 = fresh.app.test_client()
        k = 18000
        while not stop.is_set():
            r = c2.post("/set_emotion_probs", json={"t0": k * 200, "t1": k * 200 + 200, "n": 6,
                                                    "probs": onehotish("Happy"), "classifier": "cnn"})
            c2.post("/set_emotion", json={"t": k * 200, "label": "Happy", "confidence": 0.9})
            if r.status_code != 200:
                errs.append(r.status_code)
            k += 1

    th = threading.Thread(target=writer)
    old_iv = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)          # 스레드 전환을 자주 일으켜 경합을 드러낸다
    th.start()
    codes = {}
    try:
        t_end = time.time() + 1.5
        while time.time() < t_end:
            try:
                fresh._pick_dominant_mass(0, 10 ** 9)
                fresh._pick_dominant_ko(0, 10 ** 9)
            except RuntimeError as e:     # deque mutated during iteration
                errs.append(repr(e))
            r = client.post("/emotion/resolve_one", json={"since_ms": 0, "until_ms": 10 ** 9})
            codes[r.status_code] = codes.get(r.status_code, 0) + 1
            client.get("/debug/emo_history?limit=2000")
    finally:
        stop.set()
        th.join()
        sys.setswitchinterval(old_iv)
    assert errs == [] and set(codes) == {200}


# ───────────────────────────── 2·9. 파서 ─────────────────────────────
@pytest.mark.parametrize("raw,expected", [
    ("안녕.<행복>.<행복>.<행복>", [("안녕...", "행복")]),
    ("안녕.<행복> !<슬픔> 그래.<중립>", [("안녕.!", "행복"), ("그래.", "중립")]),
    ("안녕.<행복> ...", [("안녕....", "행복")]),          # 구두점 꼬리 → 앞 조각에, 감정 유지
    (".<행복> 안녕.<슬픔>", [("안녕.", "슬픔")]),          # 앞 조각이 없으면 버림
    ("원주율은 3.<중립>14입니다.<행복>", [("원주율은 3.14입니다.", "행복")]),
    ("1,<행복>000원.<슬픔>", [("1,000원.", "슬픔")]),
    ("3.<중립> 14", [("3.", "중립"), ("14", None)]),       # 태그 뒤가 공백이면 문장 경계
    ("<행복>", []),
    ("<행복><슬픔> ", []),
    ("...", []),
])
def test_parse_punct_and_numbers(appmod, raw, expected):
    assert appmod.parse_tagged_script(raw) == expected


def test_tts_ellipsis_merged_and_tag_only_400(client, synth):
    r = client.post("/tts", json={"text": "안녕.<행복>.<행복>.<행복>", "emotion": "중립"})
    assert r.status_code == 200
    assert [c[:2] for c in synth.calls] == [("안녕...", "행복")]
    for text in ("<행복>", " <행복> <슬픔> ", "..."):
        r = client.post("/tts", json={"text": text})
        assert r.status_code == 400 and r.get_json()["error"] == "합성할 본문이 없습니다."
    assert len(synth.calls) == 1


# ───────────────────────────── 3. 분류기 혼재 ─────────────────────────────
def post_summary(c, t0, t1, probs, n=6, **extra):
    return c.post("/set_emotion_probs", json={"t0": t0, "t1": t1, "n": n, "probs": probs, "labels": LABELS, **extra})


P_SAD_VS_NEUTRAL = [0.05, 0.0, 0.05, 0.05, 0.25, 0.05, 0.55]   # 슬픔 .25 vs 중립 .55


def test_classifier_switch_does_not_change_past_windows(client, fresh):
    for k in range(10):
        post_summary(client, k * 200, k * 200 + 200, P_SAD_VS_NEUTRAL, classifier="hsemotion")
    assert fresh._pick_dominant(0, 2000) == ""            # hsemotion w=0.9: 중립 .495 > 슬픔 .25
    post_summary(client, 99000, 99200, P_SAD_VS_NEUTRAL, classifier="cnn")
    assert fresh._pick_dominant(0, 2000) == ""            # 이전: cnn 0.25로 바뀌어 <슬픔>이 됐다
    assert fresh._pick_dominant(99000, 99200) == "<슬픔>"  # cnn 요약은 0.25
    assert fresh._w_neutral() == 0.25                     # 표시용: 마지막 분류기


def test_mixed_classifiers_in_one_window_use_per_item_weight(client, fresh):
    # [0,1000) hsemotion 5개, [1000,2000) cnn 5개, 같은 확률
    for k in range(10):
        post_summary(client, k * 200, k * 200 + 200, P_SAD_VS_NEUTRAL,
                     classifier="hsemotion" if k < 5 else "cnn")
    m = fresh._mass_ko(0, 2000)
    d = fresh._mass_decision(0, 2000)
    neutral_each = 5 * 6 * 0.55
    w_neutral = 0.9 * neutral_each + 0.25 * neutral_each
    total = sum(v for k, v in m.items() if k != "중립") + w_neutral
    assert d["top"] == "중립" and d["share"] == pytest.approx(w_neutral / total)
    assert d["second"] == "슬픔"


def test_unknown_classifier_warns_and_uses_cnn(client, fresh, capsys):
    for k in range(10):
        post_summary(client, k * 200, k * 200 + 200, P_SAD_VS_NEUTRAL, classifier="mystery")
    assert "mystery" in capsys.readouterr().out
    assert fresh._pick_dominant(0, 2000) == "<슬픔>"       # 0.25 적용


def test_env_w_neutral_overrides_per_item(client, fresh, monkeypatch):
    for k in range(10):
        post_summary(client, k * 200, k * 200 + 200, P_SAD_VS_NEUTRAL, classifier="cnn")
    assert fresh._pick_dominant(0, 2000) == "<슬픔>"
    monkeypatch.setenv("FACEVOX_W_NEUTRAL", "1.0")
    assert fresh._pick_dominant(0, 2000) == ""


# ───────────────────────────── 4. 입력 검증 ─────────────────────────────
def raw_post(c, path, body):
    return c.post(path, data=body, content_type="application/json")


def test_set_emotion_probs_validation(client, fresh):
    ok = {"t0": 0, "t1": 200, "n": 6, "probs": onehotish("Happy")}
    assert client.post("/set_emotion_probs", json=ok).status_code == 200
    bad = [
        {**ok, "n": 0}, {**ok, "n": 1001}, {**ok, "n": 1.5}, {**ok, "n": True}, {**ok, "n": "6"},
        {**ok, "t0": 200}, {**ok, "t0": 300}, {**ok, "t1": 10_001}, {**ok, "t1": "x"},
        {**ok, "probs": [0.5] * 6}, {**ok, "probs": [0.1] * 9}, {**ok, "probs": [1.5] + [0] * 6},
        {**ok, "probs": [-0.1] + [0] * 6}, {**ok, "probs": ["a"] * 7}, {**ok, "probs": [0.1] * 8},
        {**ok, "labels": ["X"] * 7}, {**ok, "labels": "Happy"}, {**ok, "classifier": 3},
    ]
    for b in bad:
        r = client.post("/set_emotion_probs", json=b)
        assert r.status_code == 400 and r.is_json, b
    for body in ('{"t0":0,"t1":200,"n":6,"probs":[NaN,0,0,0,0,0,0]}',
                 '{"t0":0,"t1":200,"n":6,"probs":[Infinity,0,0,0,0,0,0]}',
                 '{"t0":NaN,"t1":200,"n":6,"probs":[0,0,0,1,0,0,0]}', "[1,2]", "not json"):
        assert raw_post(client, "/set_emotion_probs", body).status_code == 400
    # 8클래스(Contempt 포함)는 labels가 있으면 받되, 경멸 질량은 6감정에 넣지 않는다
    labels8 = LABELS + ["Contempt"]
    r = client.post("/set_emotion_probs", json={"t0": 200, "t1": 400, "n": 6, "labels": labels8,
                                                "probs": [0, 0, 0, 0.3, 0, 0, 0, 0.7]})
    assert r.status_code == 200
    assert fresh._pick_dominant_mass(200, 400) == "<행복>"
    assert len(fresh.PROB_HISTORY) == 2


def test_set_emotion_validation(client, fresh):
    assert client.post("/set_emotion", json={"t": 1, "label": "NoFace", "confidence": 0}).status_code == 200
    bad = [{"t": "x"}, {"confidence": None}, {"confidence": 1.5}, {"confidence": "0.5"},
           {"label": "<img src=x>"}, {"label": 3}, {"tag": ["x"]}, {"t": True}]
    for b in bad:
        r = client.post("/set_emotion", json=b)
        assert r.status_code == 400 and "error" in r.get_json(), b
    assert raw_post(client, "/set_emotion", '{"t":1,"label":"Happy","confidence":NaN}').status_code == 400
    assert client.post("/set_emotion", json=[1, 2]).status_code == 400
    assert len(fresh.EMO_HISTORY) == 1


def test_tts_validation(client, synth):
    bad = [{"text": 123}, {"text": "a", "emotion": ["x"]}, {"text": "a", "emotion": "기쁨"},
           {"text": "a", "mode": "X"}, {"text": "a", "mode": 1}, {"text": "a", "format": "ogg"},
           {"text": "a", "intensity": "abc"}, {"text": "a", "intensity": True},
           {"text": "가" * 2001}, {"text": "가.<행복>" * 31}]
    for b in bad:
        r = client.post("/tts", json=b)
        assert r.status_code == 400 and r.is_json and "error" in r.get_json(), b
    assert raw_post(client, "/tts", '{"text":"a","intensity":NaN}').status_code == 400
    assert client.post("/tts", json=["a"]).status_code == 400
    assert synth.calls == []
    # 허용: 소문자 mode, 30조각, 2000자, 클램프되는 intensity
    assert client.post("/tts", json={"text": "가", "mode": "dp"}).status_code == 200
    assert synth.calls[-1][3] == "DP"
    assert client.post("/tts", json={"text": "가.<행복>" * 30}).status_code == 200
    assert client.post("/tts", json={"text": "나" * 2000, "intensity": -3}).status_code == 200
    assert synth.calls[-1][2] == 0.0


def test_body_too_large_is_413_json(client):
    r = client.post("/tts", json={"text": "가" * 40000})
    assert r.status_code == 413 and r.is_json and "error" in r.get_json()


def test_unhandled_error_is_500_json_without_detail(client, fresh, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("internal secret path /etc/x")
    monkeypatch.setattr(fresh, "_resolve", boom)
    r = client.post("/emotion/resolve_one", json={"since_ms": 0, "until_ms": 10})
    assert r.status_code == 500 and r.is_json
    assert "secret" not in r.get_data(as_text=True)


def test_resolve_one_validation(client):
    for b in ({"since_ms": 0}, {"since_ms": "0", "until_ms": 5}, {"since_ms": 0, "until_ms": 5, "w_neutral": 1.5},
              {"since_ms": 0, "until_ms": 5, "w_neutral": "x"}):
        assert client.post("/emotion/resolve_one", json=b).status_code == 400
    assert raw_post(client, "/emotion/resolve_one", '{"since_ms":NaN,"until_ms":5}').status_code == 400
    assert client.post("/emotion/resolve_one", json=[1]).status_code == 400


def test_emo_history_limit_clamped(client, fresh):
    for i in range(10):
        client.post("/set_emotion", json={"t": i, "label": "Sad", "confidence": 0.9})
    n = lambda q: len(client.get(f"/debug/emo_history?limit={q}").get_json()["events"])
    assert n(0) == 1 and n(-3) == 1 and n(5) == 5 and n(99999) == 10 and n("x") == 10


# ───────────────────────────── 5. 0으로 나누기 ─────────────────────────────
def test_zero_weighted_mass_returns_empty(client, fresh, monkeypatch):
    monkeypatch.setenv("FACEVOX_W_NEUTRAL", "0")
    client.post("/set_emotion_probs", json={"t0": 0, "t1": 200, "n": 6, "probs": [0, 0, 0, 0, 0, 0, 1]})
    assert fresh._pick_dominant_mass(0, 200) == ""
    r = client.post("/emotion/resolve_one", json={"since_ms": 0, "until_ms": 200})
    assert r.status_code == 200 and r.get_json()["tag"] == ""
    r = client.post("/emotion/resolve_one", json={"since_ms": 0, "until_ms": 200, "w_neutral": 0})
    assert r.status_code == 200 and r.get_json()["tag"] == ""


# ───────────────────────────── 6. 폴백 만료·NoFace·정렬 ─────────────────────────────
def test_fallback_prev_expires(client, fresh):
    client.post("/set_emotion", json={"t": 0, "label": "Happy", "confidence": 0.9})
    assert fresh._pick_dominant(600_000, 602_000) == ""          # 10분 전 표정은 쓰지 않는다
    assert fresh._pick_dominant(2000, 4000) == "<행복>"           # since 전 2초 이내는 쓴다
    assert fresh._pick_dominant(2001, 4000) == ""
    assert fresh.FALLBACK_PREV_MAX_MS == 2000


def test_fallback_noface_is_neutral(client, fresh):
    client.post("/set_emotion", json={"t": 0, "label": "Happy", "confidence": 0.9})
    client.post("/set_emotion", json={"t": 1000, "label": "NoFace", "confidence": 0.9})
    assert fresh._pick_dominant(1000, 3000) == ""
    assert fresh.EMO_HISTORY[-1]["emo"] == "중립"


def test_fallback_out_of_order_events_sorted(client, fresh):
    client.post("/set_emotion", json={"t": 5000, "label": "Happy", "confidence": 0.9})
    client.post("/set_emotion", json={"t": 0, "label": "Sad", "confidence": 0.9})
    assert [e["t"] for e in fresh.EMO_HISTORY] == [0, 5000]
    assert fresh._pick_dominant(1000, 4000) == "<슬픔>"


def test_sorted_insert_full_deque(fresh):
    from collections import deque
    dq = deque([1, 3, 5], maxlen=3)
    assert fresh._insert_sorted(dq, 4, key=lambda x: x) and list(dq) == [3, 4, 5]
    assert not fresh._insert_sorted(dq, 2, key=lambda x: x) and list(dq) == [3, 4, 5]


# ───────────────────────────── 7. voice·mode 전달, DSP 직렬화 ─────────────────────────────
def fake_prosody(log, net_sleep=0.0, dsp_sleep=0.0):
    import prosody as real
    st = {"net": 0, "net_max": 0, "dsp": 0, "dsp_max": 0}
    lock = threading.Lock()

    def edge_tts_mp3(text, rate="+0%", pitch="+0Hz", volume="+0%", voice="DEFAULT", retries=2):
        log.append({"voice": voice, "rate": rate, "pitch": pitch})
        with lock:
            st["net"] += 1; st["net_max"] = max(st["net_max"], st["net"])
        time.sleep(net_sleep)
        with lock:
            st["net"] -= 1
        return b"mp3"

    def apply_dsp(y, sr, p):
        with lock:
            st["dsp"] += 1; st["dsp_max"] = max(st["dsp_max"], st["dsp"])
        time.sleep(dsp_sleep)
        with lock:
            st["dsp"] -= 1
        log.append({"dsp": p})
        return y

    ns = types.SimpleNamespace(edge_tts_mp3=edge_tts_mp3, mp3_to_array=lambda b: np.zeros(2400),
                               apply_dsp=apply_dsp, C_PRESETS=real.C_PRESETS, D_PRESETS=real.D_PRESETS,
                               DP_PRESETS=real.DP_PRESETS, norm_emotion=real.norm_emotion,
                               scale_c_preset=real.scale_c_preset, scale_dsp_params=real.scale_dsp_params,
                               SR=24000, synthesize=lambda *a, **k: b"")
    return ns, st


def e3_backend(prosody_ns, voice="ko-KR-InJoonNeural"):
    b = backends.EdgeBackend(voice=voice, use_e3=False)
    b.prosody, b.prosody_mode = prosody_ns, "D"
    return b


def test_e3_path_passes_voice_and_mode():
    log = []
    b = e3_backend(fake_prosody(log)[0])
    res = b.synthesize("안녕", "행복")
    assert res.fmt == "wav" and log[0]["voice"] == "ko-KR-InJoonNeural"
    assert log[0]["pitch"] == "+65Hz" and "dsp" in log[1]           # D: C 프리셋 + PSOLA
    log.clear()
    b.synthesize("안녕", "행복", mode="C")
    assert log == [{"voice": "ko-KR-InJoonNeural", "rate": "+0%", "pitch": "+65Hz"}]   # C: DSP 없음
    log.clear()
    b.synthesize("안녕", "행복", mode="DP")
    assert log[0]["pitch"] == "+0Hz" and log[1]["dsp"]["f0_shift"] == pytest.approx(6.08)
    assert b.describe("행복", mode="DP")["mode"] == "edge+prosody(E3,DP)"
    assert b.resolve_mode("dp") == "DP" and b.resolve_mode(None) == "D"


def test_dsp_serialized_network_parallel():
    log = []
    ns, st = fake_prosody(log, net_sleep=0.15, dsp_sleep=0.03)
    b = e3_backend(ns)
    ths = [threading.Thread(target=b.synthesize, args=(f"문장{i}", "슬픔")) for i in range(4)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    assert st["net_max"] >= 2 and st["dsp_max"] == 1


# ───────────────────────────── 8. 오류 분류 ─────────────────────────────
def test_e3_network_errors_wrapped():
    import aiohttp
    from edge_tts.exceptions import NoAudioReceived
    ns, _ = fake_prosody([])
    b = e3_backend(ns)
    for exc in (NoAudioReceived("No audio was received."), aiohttp.ClientConnectionError("down"),
                ConnectionResetError("reset"), TimeoutError("slow")):
        ns.edge_tts_mp3 = lambda *a, _e=exc, **k: (_ for _ in ()).throw(_e)
        with pytest.raises(TTSNetworkError):
            b.synthesize("a", "행복")
    ns.edge_tts_mp3 = lambda *a, **k: (_ for _ in ()).throw(TypeError("bug"))
    with pytest.raises(TypeError):                                   # 프로그래밍 오류는 감싸지 않는다
        b.synthesize("a", "행복")


@pytest.mark.parametrize("kind", ["noaudio", "aiohttp"])
def test_tts_real_backend_network_error_is_502(client, fresh, monkeypatch, kind):
    """mock이 아닌 실제 EdgeBackend.synthesize → edge_tts_bytes 경로에서 edge 예외 → 502 + 문장 번호."""
    import aiohttp
    from edge_tts.exceptions import NoAudioReceived
    attempts = []

    async def failing_stream(text, voice, rate, pitch, volume):
        attempts.append(text)
        if text == "둘.":
            raise NoAudioReceived("No audio was received.") if kind == "noaudio" \
                else aiohttp.ClientConnectionError("Cannot connect to host speech.platform.bing.com")
        return b"ID3"

    monkeypatch.setattr(backends, "_edge_stream", failing_stream)
    monkeypatch.setattr(backends, "RETRY_DELAYS", (0.0, 0.0))
    monkeypatch.setattr(fresh, "_convert", lambda a, s, d: (a, s))
    monkeypatch.setattr(fresh, "PydubAvailable", True)
    r = client.post("/tts", json={"text": "하나.<행복> 둘.<슬픔>"})
    assert r.status_code == 502
    j = r.get_json()
    assert j["index"] == 1 and j["n_segments"] == 2 and "speech.platform" not in j["error"]
    assert attempts.count("둘.") == 6          # backends 3회(백오프) × 문장 재시도 1회


def test_edge_bytes_403_not_retried(monkeypatch):
    import aiohttp

    class Handshake403(aiohttp.ClientError):
        status = 403

    attempts = []

    async def s(*a):
        attempts.append(1)
        raise Handshake403("403, message='Invalid response status'")

    monkeypatch.setattr(backends, "_edge_stream", s)
    with pytest.raises(TTSNetworkError) as ei:
        backends.edge_tts_bytes("a")
    assert ei.value.auth and attempts == [1]


def test_tts_403_is_502_without_retry(client, fresh, synth):
    synth.fail = lambda text, n: TTSNetworkError("edge-tts 인증 실패(403)", auth=True)
    r = client.post("/tts", json={"text": "가.<행복>"})
    assert r.status_code == 502 and "403" in r.get_json()["error"]
    assert len(synth.calls) == 1


def test_prosody_edge_retry_backoff_and_403(monkeypatch):
    import aiohttp
    import prosody
    sleeps, seq = [], []
    monkeypatch.setattr(prosody.time, "sleep", lambda s: sleeps.append(s))

    def run_fail_twice(coro):
        coro.close()
        seq.append(1)
        if len(seq) < 3:
            raise aiohttp.ClientConnectionError("down")
        return b"mp3"

    monkeypatch.setattr(prosody, "_run", run_fail_twice)
    assert prosody.edge_tts_mp3("a", voice="ko-KR-InJoonNeural") == b"mp3"
    assert sleeps == [0.3, 0.6]

    sleeps.clear(); seq.clear()

    def run_always_fail(coro):
        coro.close()
        seq.append(1)
        raise aiohttp.ClientConnectionError("down")

    monkeypatch.setattr(prosody, "_run", run_always_fail)
    with pytest.raises(prosody.TTSNetworkError):
        prosody.edge_tts_mp3("a")
    assert len(seq) == 3 and sleeps == [0.3, 0.6]

    class Handshake403(aiohttp.ClientError):
        status = 403

    sleeps.clear(); seq.clear()

    def run_403(coro):
        coro.close()
        seq.append(1)
        raise Handshake403("403")

    monkeypatch.setattr(prosody, "_run", run_403)
    with pytest.raises(prosody.TTSNetworkError) as ei:
        prosody.edge_tts_mp3("a")
    assert ei.value.auth and len(seq) == 1 and sleeps == []


# ───────────────────────────── A. 병렬 합성 ─────────────────────────────
def test_parallel_synthesis_preserves_order(client, fresh, synth):
    texts = [f"문장{i}." for i in range(6)]
    synth.delay = lambda t: (6 - int(t[2])) * 0.05          # 앞 문장일수록 늦게 끝남
    synth.value = lambda t: (int(t[2]) + 1) * 1000
    t0 = time.perf_counter()
    r = client.post("/tts", json={"text": "".join(f"{t}<행복>" for t in texts), "format": "wav"})
    wall = time.perf_counter() - t0
    assert r.status_code == 200 and r.mimetype == "audio/wav"
    timing = json.loads(r.headers["X-STAGE-Timing"])
    assert timing["parallel"] is True and timing["workers"] == fresh.TTS_WORKERS
    assert "synth_wall_ms" in timing and "server_total_ms" in timing
    assert 2 <= synth.max_active <= fresh.TTS_WORKERS
    assert wall < sum((6 - i) * 0.05 for i in range(6))      # 직렬(1.05 s)보다 빠름
    sr, y = read_wav(r.data)
    for i in range(6):
        mid = int((i * 0.45 + 0.1) * sr)                     # 0.2 s 문장 + 0.25 s 쉼
        assert y[mid] == (i + 1) * 1000, i
        assert y[int((i * 0.45 + 0.3) * sr)] == 0            # 쉼


def test_failed_sentence_retried_once(client, synth):
    synth.fail = lambda t, n: TTSNetworkError("x") if (t == "둘." and n == 1) else None
    r = client.post("/tts", json={"text": "하나.<행복> 둘.<슬픔> 셋.<중립>"})
    assert r.status_code == 200
    assert [c[0] for c in synth.calls].count("둘.") == 2


def test_failed_sentence_twice_is_502_with_index(client, synth):
    synth.fail = lambda t, n: TTSNetworkError("x") if t == "셋." else None
    r = client.post("/tts", json={"text": "하나.<행복> 둘.<슬픔> 셋.<중립>"})
    assert r.status_code == 502
    assert r.get_json()["index"] == 2 and r.get_json()["n_segments"] == 3
    assert [c[0] for c in synth.calls].count("셋.") == 2


# ───────────────────────────── B. 캐시 ─────────────────────────────
def test_cache_hits(client, synth):
    body = {"text": "하나.<행복> 둘.<슬픔>", "intensity": 0.5}
    r1 = client.post("/tts", json=body)
    assert r1.headers["X-STAGE-Cache"] == "0/2" and len(synth.calls) == 2
    r2 = client.post("/tts", json={**body, "intensity": 0.501, "format": "wav"})   # round(k,2) 같음, 형식 무관
    assert r2.headers["X-STAGE-Cache"] == "2/2" and len(synth.calls) == 2
    assert json.loads(r2.headers["X-STAGE-Timing"])["cache"] == "2/2"
    r3 = client.post("/tts", json={"text": "하나.<행복> 셋.<슬픔>", "intensity": 0.5})
    assert r3.headers["X-STAGE-Cache"] == "1/2" and len(synth.calls) == 3
    client.post("/tts", json={"text": "하나.<슬픔>", "intensity": 0.5})              # 감정 다르면 미스
    client.post("/tts", json={"text": "하나.<행복>", "intensity": 1.0})              # 강도 다르면 미스
    assert len(synth.calls) == 5


def test_cache_lru_eviction(client, fresh, synth, monkeypatch):
    monkeypatch.setattr(fresh, "TTS_CACHE_MAX", 2)
    for t in ("가", "나", "다"):
        client.post("/tts", json={"text": t})
    assert client.post("/tts", json={"text": "다"}).headers["X-STAGE-Cache"] == "1/1"
    assert client.post("/tts", json={"text": "가"}).headers["X-STAGE-Cache"] == "0/1"   # 밀려남
    assert len(fresh._CACHE) == 2


def test_cache_disabled_by_env(client, fresh, synth, monkeypatch):
    monkeypatch.setattr(fresh, "TTS_CACHE_ON", False)
    for _ in range(2):
        assert client.post("/tts", json={"text": "가"}).headers["X-STAGE-Cache"] == "0/1"
    assert len(synth.calls) == 2 and len(fresh._CACHE) == 0
    assert client.get("/debug/backend").get_json()["cache"]["enabled"] is False


def test_cache_key_includes_backend_mode_voice(fresh):
    k = fresh._cache_key("문장.", "행복", 0.504, None)
    assert k == (fresh.BACKEND.name, fresh.BACKEND.resolve_mode(None), fresh.BACKEND.voice, "문장.", "행복", 0.5)


# ───────────────────────────── C. /tts_segment ─────────────────────────────
def test_tts_segment_prefetch_then_tts_hits(client, synth):
    r = client.post("/tts_segment", json={"text": "비가 오네요.", "emotion": "슬픔", "intensity": 0.8})
    assert r.status_code == 200 and r.mimetype == "audio/wav" and r.data[:4] == b"RIFF"
    assert r.headers["X-STAGE-Cache"] == "0/1"
    assert client.post("/tts_segment", json={"text": "비가 오네요.", "emotion": "슬픔", "intensity": 0.8}
                       ).headers["X-STAGE-Cache"] == "1/1"
    r = client.post("/tts", json={"text": "비가 오네요.<슬픔> 그래.<행복>", "intensity": 0.8})
    assert r.headers["X-STAGE-Cache"] == "1/2"
    assert [c[0] for c in synth.calls] == ["비가 오네요.", "그래."]
    # 태그가 붙은 문장 하나도 받는다(태그 감정 우선)
    assert client.post("/tts_segment", json={"text": "그래.<행복>", "intensity": 0.8}).headers["X-STAGE-Cache"] == "1/1"


def test_tts_segment_validation_and_error(client, synth):
    assert client.post("/tts_segment", json={"text": "하나.<행복> 둘.<슬픔>"}).status_code == 400
    assert client.post("/tts_segment", json={"text": "<행복>"}).status_code == 400
    assert client.post("/tts_segment", json={"text": "a", "emotion": "x"}).status_code == 400
    synth.fail = lambda t, n: TTSNetworkError("x")
    r = client.post("/tts_segment", json={"text": "a"})
    assert r.status_code == 502 and r.get_json()["index"] == 0


def test_inflight_dedupe(client, fresh, synth):
    synth.delay = lambda t: 0.3
    th = threading.Thread(target=lambda: fresh.app.test_client().post(
        "/tts_segment", json={"text": "느린 문장.", "emotion": "행복"}))
    th.start()
    time.sleep(0.1)
    r = client.post("/tts", json={"text": "느린 문장.<행복>"})
    th.join()
    assert r.headers["X-STAGE-Cache"] == "1/1" and len(synth.calls) == 1


# ───────────────────────────── D. 형식 ─────────────────────────────
def test_format_wav_and_default(client, fresh, synth):
    r = client.post("/tts", json={"text": "가.<행복>", "format": "wav"})
    assert r.mimetype == "audio/wav" and r.data[:4] == b"RIFF"
    assert json.loads(r.headers["X-STAGE-Timing"])["format"] == "wav"
    r = client.post("/tts", json={"text": "가"})
    assert r.mimetype == fresh.MIMETYPE
    r = client.post("/tts", json={"text": "가", "format": "wav"})
    assert r.mimetype == "audio/wav" and r.data[:4] == b"RIFF"


# ───────────────────────────── E. resolve_one 확장 ─────────────────────────────
def test_resolve_one_extended_fields_mass(client, fresh):
    p = [0.04, 0.04, 0.04, 0.04, 0.35, 0.04, 0.45]
    for k in range(10):
        post_summary(client, 1000 + 200 * k, 1200 + 200 * k, p, n=3, classifier="cnn")
    j = client.post("/emotion/resolve_one", json={"since_ms": 1000, "until_ms": 3000}).get_json()
    assert j["tag"] == "<슬픔>" and j["method"] == "mass" and j["second"] == "중립"
    w = 0.45 * 0.25
    assert j["share"] == pytest.approx(0.35 / (1 - 0.45 + w), abs=1e-4)
    assert j["n_frames"] == 30 and j["face_ratio"] is None          # fps 모름
    client.post("/face/status", json={"fps": 30, "face": True, "camera_on": True, "classifier": "cnn"})
    j = client.post("/emotion/resolve_one", json={"since_ms": 1000, "until_ms": 3000}).get_json()
    assert j["face_ratio"] == pytest.approx(0.5)                    # 30 ÷ (2 s × 30 fps)
    j = client.post("/emotion/resolve_one", json={"since_ms": 1000, "until_ms": 3000, "w_neutral": 1.0}).get_json()
    assert j["tag"] == "" and j["top"] == "중립" and j["second"] == "슬픔"
    assert j["share"] == pytest.approx(0.45, abs=1e-4)
    j = client.post("/emotion/resolve_one", json={"since_ms": 9000, "until_ms": 9500}).get_json()
    assert j["tag"] == "" and j["share"] == 0 and j["second"] is None and j["n_frames"] == 0


def test_resolve_one_extended_fields_duration(client):
    client.post("/set_emotion", json={"t": 0, "label": "Sad", "confidence": 0.8})
    client.post("/set_emotion", json={"t": 1600, "label": "Angry", "confidence": 0.8})
    j = client.post("/emotion/resolve_one", json={"since_ms": 1000, "until_ms": 3000}).get_json()
    assert j == {"tag": "<분노>", "method": "duration", "top": "분노", "share": 0.7, "second": "슬픔",
                 "face_ratio": None, "n_frames": 0}


# ───────────────────────────── F. /face/* ─────────────────────────────
def test_face_status(client):
    assert client.get("/face/status").get_json()["connected"] is False
    r = client.post("/face/status", json={"t": 123, "fps": 29.5, "face": True, "classifier": "hsemotion",
                                          "camera_on": True})
    assert r.get_json() == {"status": "ok", "camera_paused": False}
    j = client.get("/face/status").get_json()
    assert j["connected"] is True and j["fps"] == 29.5 and j["face"] is True and j["classifier"] == "hsemotion"
    assert j["camera_on"] is True and 0 <= j["age_s"] < 5
    for b in ({"fps": "x"}, {"fps": -1}, {"face": "yes"}, {"camera_on": 1}, {"classifier": 5}):
        assert client.post("/face/status", json=b).status_code == 400
    assert client.post("/face/status", json=[1]).status_code == 400


def test_face_control(client):
    assert client.get("/face/control").get_json() == {"camera_paused": False}
    assert client.post("/face/control", json={"camera_paused": True}).get_json() == {"camera_paused": True}
    assert client.get("/face/control").get_json() == {"camera_paused": True}
    assert client.post("/face/status", json={"face": False}).get_json()["camera_paused"] is True
    assert client.post("/face/control", json={"camera_paused": "no"}).status_code == 400
    assert client.post("/face/control", json={}).status_code == 400


def test_face_clear(client, fresh):
    client.post("/set_emotion", json={"t": 0, "label": "Happy", "confidence": 0.9})
    post_summary(client, 0, 200, onehotish("Happy"), classifier="hsemotion")
    r = client.post("/face/clear")
    assert r.get_json() == {"status": "ok", "cleared": {"events": 1, "summaries": 1}}
    assert len(fresh.EMO_HISTORY) == 0 and len(fresh.PROB_HISTORY) == 0
    assert client.get("/debug/backend").get_json()["tagging"] == "duration"


# ───────────────────────────── G. 보관 길이·재계산 속도 ─────────────────────────────
def test_history_sizes_and_50_sentence_retag_under_1s(client, fresh):
    assert fresh.PROB_HISTORY.maxlen == 18000 and fresh.EMO_HISTORY.maxlen == 2000
    rng = np.random.default_rng(0)
    for k in range(18000):
        fresh.PROB_HISTORY.append((k * 200, k * 200 + 200, 6, tuple(LABELS),
                                   rng.dirichlet(np.ones(7)).tolist(), "cnn"))
    t0 = time.perf_counter()
    for i in range(50):
        a = 3_000_000 + i * 4000
        r = client.post("/emotion/resolve_one", json={"since_ms": a, "until_ms": a + 3500})
        assert r.status_code == 200
    assert time.perf_counter() - t0 < 1.0
    # 이분 탐색 결과가 전체 순회와 같다
    for a, b in ((0, 1000), (3_599_000, 3_600_500), (1234, 98765)):
        full = dict.fromkeys(fresh.KO6, 0.0)
        for x0, x1, n, labels, probs, _ in fresh.PROB_HISTORY:
            ov = min(x1, b) - max(x0, a)
            if ov > 0:
                for lab, v in zip(labels, probs):
                    full[fresh.LABEL_TO_KO[lab]] += ov / (x1 - x0) * n * v
        got = fresh._mass_ko(a, b)
        assert all(got[k] == pytest.approx(full[k]) for k in fresh.KO6)
