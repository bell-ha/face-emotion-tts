"""STAGE TTS 서버 (Flask).

- 얼굴 감정 이벤트 수신(/set_emotion: 라벨 전환, /set_emotion_probs: 0.2초 확률 요약)
- 문장 구간 지배 감정 계산(/emotion/resolve_one): 확률 요약이 있으면 확률 질량 적분(E5),
  없으면(구버전 클라이언트) 라벨 전환 이벤트의 지속 시간(졸업논문 방식)
- 문장별 감정 태그(<행복> 등) 파싱 후 문장마다 감정 프리셋으로 합성하여 이어 붙임(/tts).
  문장별 합성은 스레드 풀로 동시에(네트워크 단계만 병렬, PSOLA는 backends.DSP_LOCK으로 직렬),
  합성 결과는 LRU 캐시에 두고 /tts_segment로 미리 합성할 수 있다.
- 표정 클라이언트 상태(/face/status)·카메라 제어 플래그(/face/control)·기록 비우기(/face/clear)
- TTS 백엔드: OPENAI_API_KEY가 있으면 gpt-4o-mini-tts(+instructions), 없으면 edge (무료 온라인 TTS + 로컬 운율 후처리)
  (TTS_BACKEND=openai|edge|auto 로 강제 가능, backends.py 참고)
"""
from flask import Flask, request, send_file, render_template, jsonify
from werkzeug.exceptions import HTTPException
from io import BytesIO
import bisect, json, logging, math, os, re, string, threading, time
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
    load_dotenv()
except Exception:
    pass

from backends import make_backend, TTSNetworkError, SynthResult
from backends import _is_network_error as is_tts_network_error

# ───────────────────────────── 선택적 오디오 병합/후처리 ─────────────────────────────
try:
    from pydub import AudioSegment
    try:
        from pydub.utils import which
        FFMPEG_OK = bool(which("ffmpeg")) and bool(which("ffprobe"))
    except Exception:
        FFMPEG_OK = False
    PydubAvailable = True
except Exception:
    PydubAvailable = False
    FFMPEG_OK = False

# 출력 포맷 자동 결정: ffmpeg 있으면 mp3, 없으면 wav
OUTPUT_FORMAT = "mp3" if (PydubAvailable and FFMPEG_OK) else "wav"
MIMETYPE = "audio/mpeg" if OUTPUT_FORMAT == "mp3" else "audio/wav"
OUT_EXT = "mp3" if OUTPUT_FORMAT == "mp3" else "wav"
MIMETYPES = {"mp3": "audio/mpeg", "wav": "audio/wav"}

app = Flask(__name__, template_folder=str(Path(__file__).resolve().parent / "templates"))
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024        # 요청 본문 상한(초과 시 413 JSON)
log = logging.getLogger("facevox")


def _quiet() -> bool:
    return os.getenv("FACEVOX_QUIET") == "1"


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(os.getenv(name, str(default)))))
    except ValueError:
        return default


# ───────────────────────────── 입력 검증 ─────────────────────────────
class InputError(ValueError):
    """요청 형식 오류 → 400 JSON {"status": "error", "error": 메시지}."""


T_ABS_MAX = 10 ** 15      # 시각(ms) 절댓값 상한


def _json_body() -> dict:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise InputError("JSON 객체 본문이 필요합니다.")
    return data


def _finite(v, name: str, lo=None, hi=None) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise InputError(f"{name}: 숫자가 필요합니다.")
    x = float(v)
    if not math.isfinite(x):
        raise InputError(f"{name}: 유한한 숫자가 필요합니다.")
    if (lo is not None and x < lo) or (hi is not None and x > hi):
        raise InputError(f"{name}: {lo}–{hi} 범위여야 합니다.")
    return x


def _time_ms(v, name: str) -> int:
    if isinstance(v, int) and not isinstance(v, bool):
        if abs(v) > T_ABS_MAX:
            raise InputError(f"{name}: 범위를 벗어났습니다.")
        return v
    return int(_finite(v, name, -T_ABS_MAX, T_ABS_MAX))


def _int_in(v, name: str, lo: int, hi: int) -> int:
    x = _finite(v, name, lo, hi)
    if not float(x).is_integer():
        raise InputError(f"{name}: 정수가 필요합니다.")
    return int(x)


def _opt_str(data: dict, key: str, max_len: int = 64):
    v = data.get(key)
    if v is None:
        return None
    if not isinstance(v, str) or len(v) > max_len:
        raise InputError(f"{key}: {max_len}자 이하 문자열이어야 합니다.")
    return v


def _opt_bool(data: dict, key: str, default=None):
    v = data.get(key)
    if v is None:
        return default
    if not isinstance(v, bool):
        raise InputError(f"{key}: true/false여야 합니다.")
    return v


# ───────────────────────── 얼굴 감정 이벤트(메모리 버퍼) ───────────────────────────
# face_emotion.py → POST /set_emotion 로 들어오는 이벤트 저장 (t 순서로 정렬 삽입)
# 예: {"t": 1723871123456, "label": "Happy", "tag": "", "confidence": 0.82}
EMO_HISTORY = deque(maxlen=2000)
# EMO_HISTORY·PROB_HISTORY의 쓰기와 읽기 스냅샷은 이 락 아래에서(요청 스레드끼리 deque 순회·변경이 겹치지 않게)
HIST_LOCK = threading.Lock()

# 영문 라벨 → 한국어 6감정 (Disgust→분노). "NoFace"/"no face"(얼굴 없음)는 중립으로 취급.
LABEL_TO_KO = {
    "Happy": "행복",
    "Sad": "슬픔",
    "Angry": "분노",
    "Disgust": "분노",
    "Surprise": "놀람",
    "Fear": "두려움",
    "Neutral": "중립",
    "no face": "중립",
    "NoFace": "중립",
}

# 원 태그 → 한국어 감정 (라벨 없을 때 폴백)
TAG_TO_KO = {
    "<laugh>": "행복",
    "<sigh>": "슬픔",
    "<gasp>": "놀람",   # Surprise/Fear 공통 태그였으나 기본값은 놀람으로
    "<groan>": "분노",
    "<cough>": "분노",  # Disgust 매핑
    "": "중립",
}

# 폴백(지속 시간) 판정에서 구간 시작 전 마지막 이벤트는 since 전 이 시간 안일 때만 쓴다
FALLBACK_PREV_MAX_MS = 2000


def _event_to_ko(label: str, tag: str) -> str:
    if label in LABEL_TO_KO:
        return LABEL_TO_KO[label]
    return TAG_TO_KO.get(tag or "", "중립")


def _insert_sorted(dq: deque, item, key) -> bool:
    """t 순서를 지키며 넣는다(대부분 끝에 append). 가득 찼는데 가장 오래된 것보다 이르면 버리고 False.
    HIST_LOCK 아래에서 부른다."""
    k = key(item)
    if not dq or key(dq[-1]) <= k:
        dq.append(item)
        return True
    if dq.maxlen is not None and len(dq) >= dq.maxlen:
        if k < key(dq[0]):
            return False
        dq.popleft()
    dq.insert(bisect.bisect_right(dq, k, key=key), item)
    return True


def _segment_durations_ko(t0: int, t1: int, conf_thresh: float = 0.5) -> dict:
    """[t0,t1] 구간 내 한국어 감정별 누적 지속(ms) 계산.
    구간 시작 전 마지막 이벤트는 t0 - FALLBACK_PREV_MAX_MS 이후일 때만 시작 상태로 쓴다(오래된 표정 무시)."""
    if t1 <= t0:
        return {}
    with HIST_LOCK:
        hist = list(EMO_HISTORY)
    if not hist:
        return {}

    # 구간 시작 직전 상태 (만료 규칙 적용)
    prev = None
    for e in hist:
        if e["t"] <= t0:
            prev = e
        else:
            break
    if prev is not None and prev["t"] < t0 - FALLBACK_PREV_MAX_MS:
        prev = None

    prev_t = t0
    prev_emo = prev.get("emo", "중립") if prev else None
    prev_conf = prev.get("confidence", 0.0) if prev else 0.0
    durs = {}

    for e in hist:
        if e["t"] <= t0:
            continue
        if e["t"] >= t1:
            break
        dt = e["t"] - prev_t
        if dt > 0 and prev_emo is not None and prev_conf >= conf_thresh:
            durs[prev_emo] = durs.get(prev_emo, 0) + dt
        prev_t = e["t"]
        prev_emo = e.get("emo", "중립")
        prev_conf = e.get("confidence", 0.0)

    # 꼬리
    dt_last = t1 - prev_t
    if dt_last > 0 and prev_emo is not None and prev_conf >= conf_thresh:
        durs[prev_emo] = durs.get(prev_emo, 0) + dt_last
    return durs


def _duration_decision(t0: int, t1: int, conf_thresh: float = 0.5, min_ratio: float = 0.4) -> dict:
    """지속 시간 방식 판정: {"tag", "top", "share"(1위 ms ÷ 구간 길이), "second"}."""
    res = {"tag": "", "top": None, "share": 0.0, "second": None}
    durs = _segment_durations_ko(t0, t1, conf_thresh)
    if not durs:
        return res
    ranked = sorted(durs.items(), key=lambda kv: kv[1], reverse=True)   # 안정 정렬: 동점이면 먼저 나온 감정
    emo, best_ms = ranked[0]
    share = best_ms / max(1, t1 - t0)
    res.update(top=emo, share=share,
               second=ranked[1][0] if len(ranked) > 1 and ranked[1][1] > 0 else None)
    if emo != "중립" and share >= min_ratio:
        res["tag"] = f"<{emo}>"
    return res


def _pick_dominant_ko(t0: int, t1: int, conf_thresh: float = 0.5, min_ratio: float = 0.4) -> str:
    return _duration_decision(t0, t1, conf_thresh, min_ratio)["tag"]


# ─────────────── 확률 질량 문장 태깅 (E5, experiments/E5_improvements README 6.2) ───────────────
# face_emotion.py → POST /set_emotion_probs 로 0.2초마다 들어오는 원시 확률 요약
# 항목: (t0_ms, t1_ms, n_frames, labels, probs, classifier) — t0 순서로 정렬, 0.2 s × 18000 = 약 1시간
PROB_HISTORY = deque(maxlen=18000)
KO6 = ["분노", "두려움", "행복", "슬픔", "놀람", "중립"]
DEFAULT_LABELS = ("Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral")
PROB_IGNORED_LABELS = {"Contempt"}     # 8클래스 분류기의 경멸: 받아 두되 6감정 질량에는 넣지 않는다
MAX_SUMMARY_SPAN_MS = 10_000           # 요약 한 개의 최대 길이(검증·구간 검색 범위)

# 중립 억제 가중치(E5 dev 배우에서 고른 값). 분류기 이름은 클라이언트 요약 payload의 "classifier".
# 요약마다 분류기를 저장하고, 질량 합산 때 요약별로 그 분류기의 가중치를 쓴다(분류기가 섞여도 과거 구간 불변).
W_NEUTRAL_BY_CLASSIFIER = {"cnn": 0.25, "hsemotion": 0.9}
W_NEUTRAL_DEFAULT = W_NEUTRAL_BY_CLASSIFIER["cnn"]
PROB_STATE = {"classifier": None}   # 마지막 요약의 분류기 이름(표시용)
_WARNED = set()


def _warn_once(key: str, msg: str):
    if key not in _WARNED:
        _WARNED.add(key)
        log.warning(msg)
        print(f"[warn] {msg}")


def _w_env():
    env = os.getenv("FACEVOX_W_NEUTRAL", "").strip()
    if env:
        try:
            w = float(env)
            if math.isfinite(w):
                return w
        except ValueError:
            pass
        _warn_once("env:" + env, f"FACEVOX_W_NEUTRAL={env!r} 무시")
    return None


def _w_for(classifier) -> float:
    """요약 하나의 중립 가중치: 환경변수 FACEVOX_W_NEUTRAL > 분류기 이름별 값 > cnn 값(모르는 이름은 경고)."""
    env = _w_env()
    if env is not None:
        return env
    if classifier is None:
        return W_NEUTRAL_DEFAULT
    w = W_NEUTRAL_BY_CLASSIFIER.get(classifier)
    if w is None:
        _warn_once("clf:" + str(classifier), f"알 수 없는 classifier {classifier!r}: 중립 가중치 cnn 값 {W_NEUTRAL_DEFAULT} 사용")
        return W_NEUTRAL_DEFAULT
    return w


def _w_neutral() -> float:
    """표시용: 마지막 요약의 분류기 기준 중립 가중치(실제 합산은 요약별 _w_for)."""
    return _w_for(PROB_STATE["classifier"])


def _overlapping_summaries(t0: int, t1: int) -> list:
    """[t0,t1]과 겹칠 수 있는 요약(시작 시각 순). 요약 길이 ≤ MAX_SUMMARY_SPAN_MS라 이분 탐색으로 자른다."""
    with HIST_LOCK:
        snap = list(PROB_HISTORY)
    lo = bisect.bisect_left(snap, t0 - MAX_SUMMARY_SPAN_MS, key=lambda x: x[0])
    hi = bisect.bisect_left(snap, t1, key=lambda x: x[0])
    return snap[lo:hi]


def _mass_parts(t0: int, t1: int):
    """(6감정 질량(가중 전), 분류기별 중립 질량, 겹친 비율로 나눈 얼굴 프레임 수)."""
    m = dict.fromkeys(KO6, 0.0)
    neutral_by_clf = {}
    n_frames = 0.0
    for a, b, n, labels, probs, clf in _overlapping_summaries(t0, t1):
        ov = min(b, t1) - max(a, t0)
        if ov > 0 and b > a:
            w = (ov / (b - a)) * n
            n_frames += w
            for lab, v in zip(labels, probs):
                ko = LABEL_TO_KO.get(lab)
                if ko is None:          # Contempt 등 6감정 밖 라벨
                    continue
                m[ko] += w * v
                if ko == "중립":
                    neutral_by_clf[clf] = neutral_by_clf.get(clf, 0.0) + w * v
    return m, neutral_by_clf, n_frames


def _mass_ko(t0: int, t1: int) -> dict:
    """[t0,t1]과 겹치는 요약을 (겹친 비율 × 프레임 수)로 가중 합산한 6감정 확률 질량 (Disgust→분노)."""
    return _mass_parts(t0, t1)[0]


def _mass_decision(t0: int, t1: int, w_neutral: float = None, r_min: float = 0.0) -> dict:
    """중립 질량에 가중치를 곱한 뒤 argmax. w_neutral을 주면 모든 요약에 그 값, 없으면 요약별 분류기 값.
    반환 {"tag", "top", "share"(가중 후 1위 비율), "second", "n_frames"(float)}."""
    m, neutral_by_clf, n_frames = _mass_parts(t0, t1)
    res = {"tag": "", "top": None, "share": 0.0, "second": None, "n_frames": n_frames}
    if sum(m.values()) <= 0:
        return res
    if w_neutral is None:
        m["중립"] = sum(_w_for(c) * v for c, v in neutral_by_clf.items())
    else:
        m["중립"] *= w_neutral
    total = sum(m.values())
    if not total > 0:               # 가중 후 0 이하(예: 중립만 있고 w=0) 또는 NaN
        return res
    emo = max(m, key=m.get)            # 동점이면 KO6 앞쪽 (np.argmax와 같음)
    share = m[emo] / total
    rest = {k: v for k, v in m.items() if k != emo}
    second = max(rest, key=rest.get)
    res.update(top=emo, share=share, second=second if rest[second] > 0 else None)
    if emo != "중립" and not share < r_min:
        res["tag"] = f"<{emo}>"
    return res


def _pick_dominant_mass(t0: int, t1: int, w_neutral: float = None, r_min: float = 0.0) -> str:
    """중립 질량에 w_neutral을 곱한 뒤 argmax. 중립이 이기거나 1위 비율이 r_min 미만이면 ""."""
    return _mass_decision(t0, t1, w_neutral, r_min)["tag"]


def _tagging_method() -> str:
    return "mass" if PROB_HISTORY else "duration"


def _pick_dominant(t0: int, t1: int) -> str:
    """확률 요약이 들어온 적이 있으면 질량 방식, 아니면 졸업논문 방식으로 폴백."""
    if PROB_HISTORY:
        return _pick_dominant_mass(t0, t1)
    # 필요시 더 자주 태그 나오도록 완화: conf_thresh=0.45, min_ratio=0.3
    return _pick_dominant_ko(t0, t1, conf_thresh=0.5, min_ratio=0.4)


# ───────────────────────── 표정 클라이언트 상태·제어 ─────────────────────────
FACE_LOCK = threading.Lock()
FACE_STATE = {"status": None, "recv": None}   # 마지막 /face/status 와 받은 시각(time.time())
FACE_CONTROL = {"camera_paused": False}
FACE_STALE_S = 5.0                             # 이보다 오래 소식이 없으면 connected=false


def _face_fps():
    with FACE_LOCK:
        st = FACE_STATE["status"]
    fps = st.get("fps") if st else None
    return fps if fps and fps > 0 else None


def _resolve(t0: int, t1: int, w_neutral: float = None) -> dict:
    """/emotion/resolve_one 응답 본문."""
    method = _tagging_method()
    out = {"tag": "", "method": method, "top": None, "share": 0.0, "second": None,
           "face_ratio": None, "n_frames": 0}
    if t1 <= t0:
        return out
    if method == "mass":
        d = _mass_decision(t0, t1, w_neutral)
        nf = d["n_frames"]
        fps = _face_fps()
        if fps:
            out["face_ratio"] = round(min(1.0, nf / ((t1 - t0) / 1000.0 * fps)), 4)
        out["n_frames"] = int(round(nf))
    else:
        d = _duration_decision(t0, t1, conf_thresh=0.5, min_ratio=0.4)
    out.update(tag=d["tag"], top=d["top"], share=round(float(d["share"]), 4), second=d["second"])
    return out

# ───────────────────────────── 감정별 프리셋(여성 화자) ─────────────────────────────
# 허용 음성: alloy, echo, fable, onyx, nova, shimmer, coral, verse, ballad, ash, sage
EMOTION_PRESETS = {
    "행복": {
        "instruction": (
            "같은 여성 화자(한 사람)로 유지하되, 매우 행복한 감정이 또렷하게 들리도록 "
            "밝은 피치와 높은 에너지로, 리듬을 가볍고 경쾌하게 말해. "
            "호흡은 짧고 가볍게. 억양은 위쪽으로 열어. "
            "추가 감탄사나 웃음소리 없이, 오직 따옴표 안 문장만."
        ),
        "voice": "shimmer",
        "speed": 1.22,
    },
    "슬픔": {
        "instruction": (
            "같은 여성 화자(한 사람)로 유지하되, 깊은 슬픔이 분명하게 느껴지도록 "
            "낮은 피치와 낮은 에너지로, 속도는 느리게 말해. "
            "호흡은 길고 무겁되 소리를 추가하지는 마. 억양 폭을 줄여 평탄하게. "
            "추가 멘트 없이 오직 따옴표 안 문장만."
        ),
        "voice": "shimmer",
        "speed": 0.85,
    },
    "분노": {
        "instruction": (
            "같은 여성 화자(한 사람)로 유지하되, 분노가 명확하게 들리도록 "
            "낮은 피치와 강한 어택으로 선명하게 발음해. "
            "호흡은 짧고 단단하게, 문장 내 쉼을 줄이고 밀도 있게. "
            "추가 멘트 없이 오직 따옴표 안 문장만."
        ),
        "voice": "shimmer",
        "speed": 1.15,
    },
    "놀람": {
        "instruction": (
            "같은 여성 화자(한 사람)로 유지하되, 놀람이 즉시 느껴지도록 "
            "시작을 높은 피치와 강한 어택으로, 이후 살짝 안정시키며 말해. "
            "호흡은 짧고 반응적이되 소리 추가는 금지. "
            "추가 멘트 없이 오직 따옴표 안 문장만."
        ),
        "voice": "shimmer",
        "speed": 1.25,
    },
    "두려움": {
        "instruction": (
            "같은 여성 화자(한 사람)로 유지하되, 두려움이 분명히 느껴지도록 "
            "낮은 피치에 약간 위축된 톤으로 작게 말해. "
            "속도는 조금 느리게, 단어 사이 간격을 아주 약간 늘려 긴장을 만들되 "
            "추가 소리(한숨/떨림 효과)는 넣지 마. "
            "추가 멘트 없이 오직 따옴표 안 문장만."
        ),
        "voice": "shimmer",
        "speed": 0.92,
    },
    "중립": {
        "instruction": (
            "같은 여성 화자(한 사람)로 유지하되, 감정 개입 없이 중립적으로 "
            "중간 피치와 표준 속도로 담담하게 말해. "
            "억양 과장 금지. 추가 멘트 없이 오직 따옴표 안 문장만."
        ),
        "voice": "shimmer",
        "speed": 1.0,
    },
}
VALID_EMOTIONS = set(EMOTION_PRESETS.keys())


# ───────────────────────────── TTS 백엔드 ─────────────────────────────
BACKEND = make_backend(EMOTION_PRESETS, response_format=OUTPUT_FORMAT)
USE_REWRITE = (BACKEND.name == "openai") and os.getenv("FACEVOX_REWRITE", "1") != "0"

VALID_MODES = ("D", "DP", "C")           # edge 운율 모드(요청 "mode"); 없으면 서버 기본(FACEVOX_PROSODY_MODE)
VALID_FORMATS = ("mp3", "wav")           # 요청 "format"; mp3는 ffmpeg가 없으면 wav로 나간다
MAX_TEXT_CHARS = 2000
MAX_SEGMENTS = 30
PAUSE_MS = 250                           # 문장 사이 쉼
TTS_WORKERS = _env_int("FACEVOX_TTS_WORKERS", 4, 1, 16)
TTS_CACHE_MAX = 256
TTS_CACHE_MAX_BYTES = _env_int("FACEVOX_TTS_CACHE_MB", 256, 1, 4096) * 1024 * 1024
TTS_CACHE_ON = os.getenv("FACEVOX_TTS_CACHE", "1") != "0"   # 0: 캐시 끔(지연 측정용)
INFLIGHT_WAIT_S = 120.0
_EXECUTOR = ThreadPoolExecutor(max_workers=TTS_WORKERS, thread_name_prefix="facevox-tts")


def preset_for_emotion(emotion: str):
    e = (emotion or "").strip()
    preset = EMOTION_PRESETS.get(e, EMOTION_PRESETS["중립"])
    if not _quiet():
        print(f"[emotion] '{e or '중립'}' -> backend={BACKEND.name}")
    return preset["instruction"], preset["voice"], float(preset["speed"])

# ───────────────────────────── LLM 연출(부호/쉼만 조정, OpenAI 모드 전용) ─────────────
PUNCTS = set(string.punctuation) | {"…", "—", "“", "”", "‘", "’"}
def _normalize_letters(s: str) -> str:
    return "".join(ch for ch in (s or "") if (not ch.isspace()) and (ch not in PUNCTS))

def rewrite_with_instruction(text: str, instruction: str) -> str:
    """단어는 그대로, 부호/쉼/리듬만 조정(낭독용 텍스트만 반환). 키가 없으면 원문 그대로."""
    if not text or not USE_REWRITE:
        return text
    sys_msg = (
        "너는 내레이션 연출가다. 주어진 한국어 문장의 '단어'는 절대 바꾸지 말고 "
        "문장부호(쉼표, 마침표, 말줄임표 …, 대시 —, 줄바꿈)와 공백만 조정해 감정을 표현하라. "
        "단어 추가/삭제/치환 금지. 이모지/효과음/설명 금지. 결과 텍스트만 출력."
    )
    user = (
        "[감정 연출 지시]\n" + instruction + "\n\n"
        "[원문]\n" + text + "\n\n"
        "[요청]\n- 단어 유지\n- 부호/쉼/리듬만 조정\n- 결과 텍스트만 출력"
    )
    try:
        r = BACKEND.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": user}],
            temperature=0.2,
        )
        out = (r.choices[0].message.content or "").strip()
        if _normalize_letters(out) == _normalize_letters(text):
            return out
        return text
    except Exception as e:
        print("[rewrite error]", e)
        return text

# ───────────────────────────── 한국어 태그 파서 ─────────────────────────────
TAG_RE = re.compile(r"<\s*(행복|슬픔|분노|놀람|두려움|중립)\s*>")
_NUM_BEFORE_RE = re.compile(r"\d[.,]?$")     # "3." / "3," / "3" 으로 끝남
_NUM_AFTER_RE = re.compile(r"\d")            # 태그 바로 뒤가 숫자


def _has_word(s: str) -> bool:
    return any(ch.isalnum() for ch in s)


def parse_tagged_script(raw: str):
    """
    "...문장1.<행복> 문장2.<슬픔> ..." → [("문장1.", "행복"), ("문장2.", "슬픔"), ...]
    마지막 꼬리 문장은 감정 None → 전역 감정 적용
    - 태그 앞이 숫자(+ . ,)이고 바로 뒤가 숫자면("3.<중립>14") 소수점으로 보고 태그를 무시한 채 이어 붙인다.
    - 글자·숫자가 없는 조각(구두점만, 예: "안녕.<행복>.<행복>")은 앞 조각 텍스트에 붙이고 앞 조각 감정을 유지한다.
      앞 조각이 없으면 버린다. 태그만 있는 대본("<행복>")은 [].
    """
    s = (raw or "").strip()
    segs = []
    buf, pos = "", 0
    for m in TAG_RE.finditer(s):
        buf += s[pos:m.start()]
        pos = m.end()
        if _NUM_BEFORE_RE.search(buf) and _NUM_AFTER_RE.match(s, pos):
            continue
        if buf.strip():
            segs.append((buf.strip(), m.group(1)))
        buf = ""
    buf += s[pos:]
    if buf.strip():
        segs.append((buf.strip(), None))

    out = []
    for body, emo in segs:
        if _has_word(body):
            out.append((body, emo))
        elif out:
            out[-1] = (out[-1][0] + body, out[-1][1])
    return out


# ───────────────────────────── 합성(문장 하나) ─────────────────────────────
def _intensity(data: dict):
    """요청의 감정 강도 k (선택, 0~1.5 클램프, 소수 둘째 자리). 없으면 None → 백엔드 기본값(FACEVOX_INTENSITY)."""
    v = data.get("intensity")
    if v is None or v == "":
        return None
    if isinstance(v, str):
        try:
            v = float(v)
        except ValueError:
            raise InputError("intensity: 숫자가 필요합니다.")
    x = _finite(v, "intensity")
    return round(max(0.0, min(1.5, x)), 2)


def _tts_request(data: dict) -> dict:
    """/tts·/tts_segment·/debug/segments 공통 검증."""
    text = data.get("text")
    if text is None:
        text = ""
    if not isinstance(text, str):
        raise InputError("text: 문자열이어야 합니다.")
    if len(text) > MAX_TEXT_CHARS:
        raise InputError(f"text: {MAX_TEXT_CHARS}자 이하여야 합니다.")
    emo = data.get("emotion")
    if emo is None or emo == "":
        emo = data.get("style")
    if emo is None or emo == "":
        emo = "중립"
    if not isinstance(emo, str) or emo.strip() not in VALID_EMOTIONS:
        raise InputError(f"emotion: {sorted(VALID_EMOTIONS)} 중 하나여야 합니다.")
    mode = data.get("mode")
    if mode is not None and mode != "":
        if not isinstance(mode, str) or mode.upper() not in VALID_MODES:
            raise InputError(f"mode: {list(VALID_MODES)} 중 하나여야 합니다.")
        mode = mode.upper()
    else:
        mode = None
    fmt = data.get("format")
    if fmt is None or fmt == "":
        fmt = "mp3"
    if not isinstance(fmt, str) or fmt.lower() not in VALID_FORMATS:
        raise InputError(f"format: {list(VALID_FORMATS)} 중 하나여야 합니다.")
    return {"text": text.strip(), "emotion": emo.strip(), "mode": mode, "format": fmt.lower(),
            "intensity": _intensity(data)}


def _segments_for(req: dict) -> list:
    if not req["text"]:
        raise InputError("text가 비어 있습니다.")
    segs = parse_tagged_script(req["text"])
    if not segs:
        raise InputError("합성할 본문이 없습니다.")
    if len(segs) > MAX_SEGMENTS:
        raise InputError(f"문장(조각)은 {MAX_SEGMENTS}개 이하여야 합니다.")
    return segs


def tts_one(text: str, emotion: str, intensity=None, mode=None):
    """문장 하나 합성 → SynthResult (audio bytes, fmt, timings)"""
    instruction, _, _ = preset_for_emotion(emotion)
    t0 = time.perf_counter()
    perf_text = rewrite_with_instruction(text, instruction)
    rewrite_ms = (time.perf_counter() - t0) * 1000
    kw = {}
    if intensity is not None:
        kw["intensity"] = intensity
    if mode is not None:
        kw["mode"] = mode
    res = BACKEND.synthesize(perf_text, emotion, **kw)
    res.timings["rewrite_ms"] = rewrite_ms
    return res


# ───────────────────────────── 합성 캐시 (LRU) ─────────────────────────────
# 키: (backend, mode, voice, 문장 텍스트, 감정, round(k,2)) → 백엔드가 돌려준 오디오(WAV/MP3 bytes)
_CACHE = OrderedDict()
_CACHE_BYTES = [0]
_CACHE_LOCK = threading.Lock()
_INFLIGHT = {}            # 같은 키를 합성 중인 스레드가 있으면 기다렸다가 그 결과를 쓴다(/tts_segment 직후 /tts)


def _cache_key(text: str, emotion: str, intensity=None, mode=None):
    k = getattr(BACKEND, "default_intensity", 1.0) if intensity is None else intensity
    rm = BACKEND.resolve_mode(mode) if hasattr(BACKEND, "resolve_mode") else (mode or "")
    voice = BACKEND.voice_for(emotion) if hasattr(BACKEND, "voice_for") else getattr(BACKEND, "voice", "")
    return (BACKEND.name, rm, voice, text, emotion, round(float(k), 2))


def _cache_put(key, res: SynthResult):
    with _CACHE_LOCK:
        old = _CACHE.pop(key, None)
        if old is not None:
            _CACHE_BYTES[0] -= len(old.audio)
        _CACHE[key] = res
        _CACHE_BYTES[0] += len(res.audio)
        while _CACHE and (len(_CACHE) > TTS_CACHE_MAX or _CACHE_BYTES[0] > TTS_CACHE_MAX_BYTES):
            _, ev = _CACHE.popitem(last=False)
            _CACHE_BYTES[0] -= len(ev.audio)


def cache_clear():
    with _CACHE_LOCK:
        _CACHE.clear()
        _CACHE_BYTES[0] = 0


def _from_cache(res: SynthResult) -> SynthResult:
    return SynthResult(res.audio, res.fmt, {"cache_hit": True, "total_ms": 0.0}, dict(res.params))


def synth_cached(text: str, emotion: str, intensity=None, mode=None):
    """캐시를 거쳐 합성 → (SynthResult, hit). 같은 키를 다른 스레드가 합성 중이면 끝날 때까지 기다린다."""
    if not TTS_CACHE_ON:
        return tts_one(text, emotion, intensity, mode), False
    key = _cache_key(text, emotion, intensity, mode)
    owner, ev = False, None
    while True:
        with _CACHE_LOCK:
            res = _CACHE.get(key)
            if res is not None:
                _CACHE.move_to_end(key)
                return _from_cache(res), True
            ev = _INFLIGHT.get(key)
            if ev is None:
                ev = _INFLIGHT[key] = threading.Event()
                owner = True
        if owner:
            break
        if not ev.wait(INFLIGHT_WAIT_S):
            break                      # 너무 오래 걸림: 기다리지 않고 직접 합성(캐시 조율 없이)
        with _CACHE_LOCK:              # 끝난(set) 이벤트가 남아 있으면 치워서 바쁜 대기를 막는다
            if _INFLIGHT.get(key) is ev:
                _INFLIGHT.pop(key, None)
    try:
        res = tts_one(text, emotion, intensity, mode)
        if owner:
            _cache_put(key, res)
        return res, False
    finally:
        if owner:
            with _CACHE_LOCK:
                _INFLIGHT.pop(key, None)
            ev.set()


def _synth_with_retry(text: str, emotion: str, intensity=None, mode=None):
    """문장 하나: 실패하면 그 문장만 1회 재시도(403 인증 실패는 재시도하지 않음)."""
    try:
        return synth_cached(text, emotion, intensity, mode)
    except Exception as e:
        if getattr(e, "auth", False):
            raise
        log.warning("segment synth failed, retrying once: %r", e)
        return synth_cached(text, emotion, intensity, mode)


class SegmentError(Exception):
    def __init__(self, index: int, exc: BaseException):
        super().__init__(f"segment {index}: {exc!r}")
        self.index, self.exc = index, exc


def synth_segments(jobs, intensity=None, mode=None):
    """jobs: [(본문, 감정)] → ([SynthResult], hits, parallel, wall_ms). 순서 보존.
    문장이 여러 개면 스레드 풀(TTS_WORKERS)로 동시에 합성. 실패하면 SegmentError(가장 앞 실패 문장 번호)."""
    t0 = time.perf_counter()
    parallel = len(jobs) > 1 and TTS_WORKERS > 1
    results, hits = [], 0
    if parallel:
        futs = [_EXECUTOR.submit(_synth_with_retry, body, emo, intensity, mode) for body, emo in jobs]
        for i, f in enumerate(futs):
            try:
                res, hit = f.result()
            except Exception as e:
                for g in futs[i + 1:]:
                    g.cancel()
                raise SegmentError(i, e)
            results.append(res)
            hits += hit
    else:
        for i, (body, emo) in enumerate(jobs):
            try:
                res, hit = _synth_with_retry(body, emo, intensity, mode)
            except Exception as e:
                raise SegmentError(i, e)
            results.append(res)
            hits += hit
    return results, hits, parallel, (time.perf_counter() - t0) * 1000


def _convert(audio: bytes, src_fmt: str, dst_fmt: str):
    """오디오 포맷 변환 → (bytes, fmt). 할 수 없으면(pydub/ffmpeg 없음) 원본 그대로."""
    if src_fmt == dst_fmt or not PydubAvailable:
        return audio, src_fmt
    if (dst_fmt == "mp3" or src_fmt == "mp3") and not FFMPEG_OK:
        return audio, src_fmt
    out = BytesIO()
    AudioSegment.from_file(BytesIO(audio), format=src_fmt).export(
        out, format=dst_fmt, **({"bitrate": "192k"} if dst_fmt == "mp3" else {}))
    return out.getvalue(), dst_fmt


def _out_format(req_fmt: str) -> str:
    return "wav" if req_fmt == "wav" else OUTPUT_FORMAT


# ───────────────────────────── 오류 응답 ─────────────────────────────
@app.errorhandler(InputError)
def _bad_input(e):
    return jsonify({"status": "error", "error": str(e)}), 400


@app.errorhandler(HTTPException)
def _http_error(e):
    return jsonify({"status": "error", "error": e.description or e.name}), e.code


@app.errorhandler(Exception)
def _internal_error(e):
    if isinstance(e, HTTPException):
        return _http_error(e)
    log.exception("unhandled error")
    return jsonify({"status": "error", "error": "서버 내부 오류"}), 500


def _error_response(e: Exception):
    """합성 예외 → (JSON 응답, 상태 코드). 네트워크·서비스 실패는 502, 그 밖은 500(내부 문자열은 로그에만)."""
    try:
        from openai import BadRequestError, APIConnectionError, APITimeoutError, APIStatusError
        if isinstance(e, BadRequestError):
            return jsonify({"status": "error", "error": f"요청 오류: {e.message}"}), 400
        if isinstance(e, (APIConnectionError, APITimeoutError, APIStatusError)):
            log.warning("openai error: %r", e)
            return jsonify({"status": "error", "error": "TTS API 통신 오류(OpenAI)"}), 502
    except Exception:
        pass
    if isinstance(e, TTSNetworkError) or is_tts_network_error(e):
        log.warning("tts network error: %r", e)
        if getattr(e, "auth", False):
            msg = "TTS 통신 오류: edge-tts 인증 실패(403). edge-tts 7.3.1 이상인지 확인하세요."
        else:
            msg = "TTS 통신 오류: 음성 서비스(edge-tts)에 연결하지 못했습니다. 인터넷 연결을 확인하세요."
        return jsonify({"status": "error", "error": msg}), 502
    log.error("tts error: %r", e, exc_info=e)
    return jsonify({"status": "error", "error": "서버 내부 오류"}), 500


def _segment_error_response(se: SegmentError, n: int):
    resp, code = _error_response(se.exc)
    j = resp.get_json()
    j.update(index=se.index, n_segments=n)
    return jsonify(j), code


# ───────────────────────────── 라우트 ─────────────────────────────
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

# face_emotion.py가 서버 찾을 때 호출
@app.route("/get_config", methods=["GET"])
def get_config():
    return jsonify({"server": "openaiTTS", "ok": True, "backend": BACKEND.name,
                    "mode": getattr(BACKEND, "mode", BACKEND.name), "format": OUTPUT_FORMAT,
                    "emotions": list(EMOTION_PRESETS.keys()),
                    "modes": list(VALID_MODES), "formats": list(VALID_FORMATS),
                    "workers": TTS_WORKERS, "max_text_chars": MAX_TEXT_CHARS, "max_segments": MAX_SEGMENTS})

# 얼굴 감정 이벤트 수신 (라벨/태그→한국어 감정으로 표준화 저장)
@app.route("/set_emotion", methods=["POST"])
def set_emotion():
    data = _json_body()
    t = _time_ms(data["t"], "t") if data.get("t") is not None else int(time.time() * 1000)
    label = data.get("label", "Neutral")
    if not isinstance(label, str) or label not in LABEL_TO_KO:
        raise InputError(f"label: {sorted(LABEL_TO_KO)} 중 하나여야 합니다.")
    tag = data.get("tag") or ""
    if not isinstance(tag, str) or len(tag) > 32:
        raise InputError("tag: 32자 이하 문자열이어야 합니다.")
    conf = _finite(data.get("confidence", 0.0), "confidence", 0.0, 1.0)
    emo_ko = _event_to_ko(label, tag)
    ev = {
        "t": t,
        "emo": emo_ko,         # 한국어 6감정
        "label": label,        # 원 라벨
        "tag": tag,            # 원 태그(<laugh> 등)
        "confidence": conf
    }
    with HIST_LOCK:
        kept = _insert_sorted(EMO_HISTORY, ev, key=lambda e: e["t"])
    if not _quiet():
        print(f"[face] t={t} label={label} tag={tag} -> emo='{emo_ko}' conf={conf:.2f}")
    return jsonify({"status": "ok"} if kept else {"status": "ok", "dropped": True})

# 0.2초 확률 요약 수신: {"t0","t1","n","probs", "labels"(선택), "classifier"(선택)}
@app.route("/set_emotion_probs", methods=["POST"])
def set_emotion_probs():
    data = _json_body()
    t0, t1 = _time_ms(data.get("t0"), "t0"), _time_ms(data.get("t1"), "t1")
    if not t0 < t1:
        raise InputError("t0 < t1 이어야 합니다.")
    if t1 - t0 > MAX_SUMMARY_SPAN_MS:
        raise InputError(f"요약 구간은 {MAX_SUMMARY_SPAN_MS // 1000}초 이하여야 합니다.")
    n = _int_in(data.get("n"), "n", 1, 1000)
    probs = data.get("probs")
    if not isinstance(probs, list) or len(probs) not in (7, 8):
        raise InputError("probs: 길이 7(또는 8)의 리스트여야 합니다.")
    probs = [min(1.0, max(0.0, _finite(v, "probs", -1e-6, 1.0 + 1e-6))) for v in probs]
    labels = data.get("labels")
    if labels is None:
        labels = DEFAULT_LABELS
    if (not isinstance(labels, list) and labels is not DEFAULT_LABELS) or len(labels) != len(probs) \
            or any(not isinstance(lab, str) or (lab not in LABEL_TO_KO and lab not in PROB_IGNORED_LABELS)
                   for lab in labels):
        raise InputError("labels: probs와 길이가 같은 감정 라벨 리스트여야 합니다.")
    labels = DEFAULT_LABELS if list(labels) == list(DEFAULT_LABELS) else tuple(labels)
    classifier = _opt_str(data, "classifier", 32) or None
    if classifier is not None:
        _w_for(classifier)            # 모르는 이름이면 여기서 한 번 경고
    with HIST_LOCK:
        kept = _insert_sorted(PROB_HISTORY, (t0, t1, n, labels, probs, classifier), key=lambda x: x[0])
        if classifier:
            PROB_STATE["classifier"] = classifier
    return jsonify({"status": "ok"} if kept else {"status": "ok", "dropped": True})

# 문장 구간 지배 감정 → 한국어 태그("<행복>") + 판정 근거
@app.route("/emotion/resolve_one", methods=["POST"])
def resolve_one():
    data = _json_body()
    since_ms = _time_ms(data.get("since_ms"), "since_ms")
    until_ms = _time_ms(data.get("until_ms"), "until_ms")
    w = data.get("w_neutral")
    w = None if w is None else _finite(w, "w_neutral", 0.0, 1.0)
    return jsonify(_resolve(since_ms, until_ms, w))

# ── 표정 클라이언트 상태: face_emotion.py가 주기적으로 보고, 웹 UI가 읽는다
@app.route("/face/status", methods=["GET", "POST"])
def face_status():
    if request.method == "POST":
        data = _json_body()
        st = {
            "t": _time_ms(data["t"], "t") if data.get("t") is not None else int(time.time() * 1000),
            "fps": None if data.get("fps") is None else _finite(data.get("fps"), "fps", 0.0, 1000.0),
            "face": _opt_bool(data, "face"),
            "classifier": _opt_str(data, "classifier", 32),
            "camera_on": _opt_bool(data, "camera_on"),
        }
        with FACE_LOCK:
            FACE_STATE["status"], FACE_STATE["recv"] = st, time.time()
            paused = FACE_CONTROL["camera_paused"]
        return jsonify({"status": "ok", "camera_paused": paused})
    with FACE_LOCK:
        st, recv, paused = FACE_STATE["status"], FACE_STATE["recv"], FACE_CONTROL["camera_paused"]
    if st is None:
        return jsonify({"connected": False, "camera_paused": paused})
    age = max(0.0, time.time() - recv)
    return jsonify({**st, "connected": age <= FACE_STALE_S, "age_s": round(age, 3), "camera_paused": paused})

# ── 카메라 일시정지 플래그: 웹 UI가 POST, 표정 클라이언트가 1초마다 GET
@app.route("/face/control", methods=["GET", "POST"])
def face_control():
    if request.method == "POST":
        data = _json_body()
        paused = data.get("camera_paused")
        if not isinstance(paused, bool):
            raise InputError("camera_paused: true/false여야 합니다.")
        with FACE_LOCK:
            FACE_CONTROL["camera_paused"] = paused
    with FACE_LOCK:
        return jsonify({"camera_paused": FACE_CONTROL["camera_paused"]})

# ── 표정 기록 지우기(웹 UI)
@app.route("/face/clear", methods=["POST"])
def face_clear():
    with HIST_LOCK:
        n_emo, n_prob = len(EMO_HISTORY), len(PROB_HISTORY)
        EMO_HISTORY.clear()
        PROB_HISTORY.clear()
        PROB_STATE["classifier"] = None
    return jsonify({"status": "ok", "cleared": {"events": n_emo, "summaries": n_prob}})

# ── 디버그: 문장 파싱 및 적용 예정 파라미터 미리보기
@app.post("/debug/segments")
def debug_segments():
    req = _tts_request(_json_body())
    if not req["text"]:
        return jsonify({"segments": [], "backend": BACKEND.name})
    segs = parse_tagged_script(req["text"])
    if len(segs) > MAX_SEGMENTS:
        raise InputError(f"문장(조각)은 {MAX_SEGMENTS}개 이하여야 합니다.")
    out = []
    for body, emo in segs:
        applied = (emo or req["emotion"])
        instruction, voice, speed = preset_for_emotion(applied)
        perf_text = rewrite_with_instruction(body, instruction)
        desc = BACKEND.describe(applied, req["intensity"], req["mode"])
        out.append({
            "text": body,
            "emotion": applied,
            "tagged": emo is not None,
            "voice": desc.get("voice", voice),
            "speed": speed,
            "perf_text": perf_text,
            "params": desc,
        })
    return jsonify({"segments": out, "backend": BACKEND.name})

# ── 디버그: 최근 얼굴 감정 이벤트
@app.get("/debug/emo_history")
def debug_emo_history():
    try:
        limit = int(request.args.get("limit", "50"))
    except Exception:
        limit = 50
    limit = max(1, min(2000, limit))
    with HIST_LOCK:
        items = list(EMO_HISTORY)[-limit:]
    return jsonify({"events": items})


def _audio_response(raw: bytes, fmt: str, timing: dict, cache: str):
    resp = send_file(BytesIO(raw), mimetype=MIMETYPES.get(fmt, "application/octet-stream"),
                     as_attachment=False, download_name=f"tts.{fmt}", max_age=0)
    resp.headers["X-STAGE-Backend"] = BACKEND.name
    resp.headers["X-STAGE-Timing"] = json.dumps(timing)
    resp.headers["X-STAGE-Cache"] = cache
    resp.headers["Access-Control-Expose-Headers"] = "X-STAGE-Backend, X-STAGE-Timing, X-STAGE-Cache"
    return resp


# TTS: 태그가 있으면 문장별 합성(병렬)/병합, 없으면 단일 감정
@app.route("/tts", methods=["POST"])
def tts():
    t_req = time.perf_counter()
    req = _tts_request(_json_body())
    segments = _segments_for(req)
    has_tags = any(emo is not None for _, emo in segments)
    if has_tags and not PydubAvailable:
        return jsonify({"status": "error",
                        "error": "여러 문장 병합에는 pydub가 필요합니다. `pip install pydub` 후 재시도하세요."}), 400
    jobs = [(body, emo or req["emotion"]) for body, emo in segments]
    for body, emo in jobs:
        if not _quiet():
            print(f"[segment] text='{body[:20]}...' emo='{emo}'")
    try:
        results, hits, parallel, wall_ms = synth_segments(jobs, req["intensity"], req["mode"])
    except SegmentError as se:
        return _segment_error_response(se, len(jobs))
    fmt = _out_format(req["format"])

    t_m = time.perf_counter()
    if has_tags:
        combined = AudioSegment.silent(duration=0)
        pause = AudioSegment.silent(duration=PAUSE_MS)
        for res in results:
            combined += AudioSegment.from_file(BytesIO(res.audio), format=res.fmt) + pause
        out = BytesIO()
        combined.export(out, format=fmt, **({"bitrate": "192k"} if fmt == "mp3" else {}))
        raw, audio_sec = out.getvalue(), len(combined) / 1000.0
    else:
        raw, fmt = _convert(results[0].audio, results[0].fmt, fmt)
        audio_sec = None
    merge_ms = (time.perf_counter() - t_m) * 1000
    timing = {"segments": [r.timings for r in results], "parallel": parallel, "workers": TTS_WORKERS,
              "synth_wall_ms": wall_ms, "merge_export_ms": merge_ms,
              "server_total_ms": (time.perf_counter() - t_req) * 1000,
              "cache": f"{hits}/{len(results)}", "format": fmt}
    if audio_sec is not None:
        timing["audio_sec"] = audio_sec
    return _audio_response(raw, fmt, timing, f"{hits}/{len(results)}")


# 미리 합성: 문장 하나를 합성해 캐시에 넣고 WAV로 돌려준다(웹 UI가 태그가 붙는 순간 백그라운드로 호출)
@app.route("/tts_segment", methods=["POST"])
def tts_segment():
    t_req = time.perf_counter()
    req = _tts_request(_json_body())
    segs = _segments_for(req)
    if len(segs) != 1:
        raise InputError("tts_segment는 한 문장(태그 하나 이하)만 받습니다.")
    body, emo = segs[0]
    emo = emo or req["emotion"]
    try:
        res, hit = _synth_with_retry(body, emo, req["intensity"], req["mode"])
    except Exception as e:
        return _segment_error_response(SegmentError(0, e), 1)
    raw, fmt = _convert(res.audio, res.fmt, "wav")
    timing = {"segments": [res.timings], "parallel": False, "emotion": emo,
              "server_total_ms": (time.perf_counter() - t_req) * 1000, "cache": f"{int(hit)}/1", "format": fmt}
    return _audio_response(raw, fmt, timing, f"{int(hit)}/1")


@app.get("/debug/backend")
def debug_backend():
    with _CACHE_LOCK:
        cache = {"enabled": TTS_CACHE_ON, "items": len(_CACHE), "bytes": _CACHE_BYTES[0],
                 "max_items": TTS_CACHE_MAX}
    return jsonify({"backend": BACKEND.name, "mode": getattr(BACKEND, "mode", BACKEND.name),
                    "prosody_status": getattr(BACKEND, "prosody_status", None),
                    "rewrite": USE_REWRITE, "format": OUTPUT_FORMAT,
                    "pydub": PydubAvailable, "ffmpeg": FFMPEG_OK,
                    "tagging": _tagging_method(),
                    "classifier": PROB_STATE["classifier"], "w_neutral": _w_neutral(),
                    "workers": TTS_WORKERS, "cache": cache})


if __name__ == "__main__":
    print(f"[audio backend] pydub={PydubAvailable}, ffmpeg={FFMPEG_OK}, format={OUTPUT_FORMAT}")
    print(f"[tts backend] {BACKEND.name} ({getattr(BACKEND, 'mode', '')}) rewrite={USE_REWRITE} workers={TTS_WORKERS}")
    app.run(host=os.getenv("FACEVOX_HOST", "127.0.0.1"), port=int(os.getenv("FACEVOX_PORT", "5000")),
            debug=os.getenv("FLASK_DEBUG", "0") == "1", threaded=True)
