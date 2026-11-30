import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tts"))
sys.path.insert(0, str(ROOT / "face"))   # emotion_core (TensorFlow·카메라 없이 import 가능)

# 테스트는 항상 키 없는 edge 백엔드로, E3 모듈은 끄고(네트워크·DSP 의존 제거) 돌린다.
os.environ["TTS_BACKEND"] = "edge"
os.environ["FACEVOX_DISABLE_E3"] = "1"
os.environ["FACEVOX_QUIET"] = "1"
os.environ.pop("OPENAI_API_KEY", None)


def pytest_sessionfinish(session, exitstatus):
    # E5 테스트가 불러온 onnxruntime(1.31, macOS)의 텔레메트리 정적 소멸자가 프로세스 종료(exit) 때
    # 가끔 무한 대기(CPU 100%)에 빠진다 — 테스트는 다 끝났는데 pytest가 안 끝남. 텔레메트리를 끈다.
    ort = sys.modules.get("onnxruntime")
    if ort is not None and hasattr(ort, "disable_telemetry_events"):
        try:
            ort.disable_telemetry_events()
        except Exception:
            pass


@pytest.fixture(scope="session")
def appmod():
    import app as appmod  # noqa: E402
    return appmod


def _reset(appmod):
    appmod.EMO_HISTORY.clear()
    appmod.PROB_HISTORY.clear()
    appmod.PROB_STATE["classifier"] = None
    appmod.cache_clear()
    appmod.FACE_STATE.update(status=None, recv=None)
    appmod.FACE_CONTROL["camera_paused"] = False


@pytest.fixture()
def fresh(appmod, monkeypatch):
    monkeypatch.delenv("FACEVOX_W_NEUTRAL", raising=False)
    _reset(appmod)
    yield appmod
    _reset(appmod)
