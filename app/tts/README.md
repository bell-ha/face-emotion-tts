# app/tts/ — STAGE 서버와 웹 UI

Flask 서버. 얼굴 감정 이벤트를 받아 두고, 문장별 감정 태그가 붙은 대본을 문장마다 감정 프리셋으로 합성해 이어 붙인다.

## 파일

| 파일 | 설명 |
|---|---|
| `app.py` | 라우트·입력 검증, 감정 이벤트·확률 요약 버퍼, 문장 태깅(`_pick_dominant_mass`, 폴백 `_pick_dominant_ko`), 태그 파서(`parse_tagged_script`), 병렬 합성·캐시·병합 |
| `backends.py` | TTS 백엔드(`openai`, `edge`)와 선택 로직 |
| `prosody.py` | edge 백엔드의 E3 운율 프리셋과 PSOLA 후처리 |
| `templates/index.html` | 웹 UI (바닐라 JS, 빌드 불필요) |
| `requirements.txt` | 의존 패키지 |

## 백엔드

- **openai** (`OPENAI_API_KEY`가 있으면 자동): `gpt-4o-mini-tts`, 음성 `shimmer`. 감정 프리셋 지시문을 `instructions` 파라미터로, 감정별 `speed`를 함께 넘긴다. 그 전에 gpt-4o-mini가 단어는 그대로 두고 문장부호만 고쳐 준다(`FACEVOX_REWRITE=0`으로 끔).
  - 졸업논문 구현(2025)은 `instructions`를 넘기지 않아 실제로는 `speed`와 문장부호만 반영됐다. 지금 코드는 이를 고쳤다.
- **edge** (키가 없으면 자동): edge-tts `ko-KR-SunHiNeural`.
  - `app/tts/prosody.py`가 있으면 그 프리셋(rate/pitch/volume)과 parselmouth PSOLA 후처리(F0 범위·이동·윤곽, 템포, 스펙트럼 기울기, 이득)를 쓴다(`FACEVOX_PROSODY_MODE=D`, 기본 = 논문 주 조건). `C`는 프리셋만, `DP`(D-psola)는 중립 edge-tts 위에 PSOLA로 모든 운율 변화를 준다(화자 보존형).
  - 감정 강도 k: 요청 JSON의 `intensity`(0–1.5, 기본 1.0 = 고정 프리셋, 0 = 중립). 웹 UI 슬라이더로 조절. 기본값은 `FACEVOX_INTENSITY`. OpenAI 백엔드에서는 쓰지 않는다.
  - 없으면 `backends.py`의 `EDGE_PRESETS`(rate/pitch/volume)만 쓴다.
  - edge-tts는 Microsoft 온라인 서비스다. 키는 필요 없지만 인터넷 연결이 필요하다. edge-tts 7.3.1 이상이 필요하다(7.2.8은 2026-11부터 인증 실패 403).

`TTS_BACKEND=openai|edge|auto`로 강제할 수 있다. 현재 상태는 `GET /debug/backend`로 확인한다.

## 실행

```bash
pip install -r requirements.txt
python app.py                  # http://127.0.0.1:5000  (FACEVOX_PORT로 변경)
```

macOS에서는 AirPlay 수신 모드가 5000번 포트를 함께 쓰므로 `localhost` 대신 `127.0.0.1`로 접속한다.

## 웹 UI

1. **Start**를 누르고 대본을 입력한다. 문장 끝 부호(`.` `!` `?` `…`, 연속된 부호는 하나로 봄) 뒤에 공백·줄바꿈이 오거나 0.4초 입력이 없으면, 그 문장의 첫 글자를 친 시각부터의 구간을 `/emotion/resolve_one`에 보내 태그를 받아 문장 끝에 넣는다. 숫자 사이의 `.`(예: 3.14)는 문장 끝으로 보지 않는다. 태그 삽입은 Ctrl+Z로 되돌릴 수 있다.
2. 미리보기 칩을 누르면 태그를 바꿀 수 있다. 신뢰도(1위 점유율)가 낮으면 칩이 흐리게, 얼굴이 거의 안 보였으면 "얼굴 미검출"로 표시된다. 문장을 쓰는 동안에는 '이번 문장에 붙을 태그'를 0.5초마다 미리 보여 준다.
3. **표정 민감도** 슬라이더는 중립 억제 가중치(`w_neutral`)를 바꾸고, 사용자가 직접 고치지 않은 자동 태그를 다시 계산한다(중립 문장이 많은 대본이면 민감도를 낮춘다).
4. **감정 강도 프리셋**: 목소리 보존(D-psola, k 0.5) / 균형(D-psola, k 1.0) / 감정 강하게(D, k 1.0, 기본). 슬라이더로 k를 직접 조절할 수도 있다.
5. 태그가 붙는 순간 그 문장을 `/tts_segment`로 미리 합성해 서버 캐시에 넣으므로, **음성 만들기**는 대부분 캐시에서 바로 끝난다. 진행 표시와 취소 버튼이 있다.
6. 오른쪽 패널은 현재 표정, 최근 20초 타임라인, 얼굴·서버 연결 상태를 보여 준다. 카메라 일시정지와 '표정 기록 지우기'를 할 수 있다. 카메라 영상은 저장·전송하지 않고 감정 확률만 이 컴퓨터의 서버로 보내며, 대본 텍스트는 합성을 위해 외부 TTS 서비스(Microsoft 또는 OpenAI)로 전송된다.

## 문장 태깅 (`/emotion/resolve_one`)

- **확률 질량(기본, E5)**: 표정 클라이언트가 0.2초마다 보낸 원시 확률 평균(`/set_emotion_probs`) 중 문장 구간 [since, until]과 겹치는 것을 (겹친 비율 × 프레임 수)로 가중 합산해 6감정 질량을 만든다(Disgust→분노). 중립 질량에 중립 억제 가중치 `w_neutral`을 곱한 뒤 가장 큰 감정을 태그로 쓰고, 중립이 이기면 `""`(기본 감정).
  - `w_neutral`: 요청에 `w_neutral`이 있으면 그 값(웹 UI 민감도 슬라이더), 없으면 환경변수 `FACEVOX_W_NEUTRAL`, 그것도 없으면 **요약마다** 보낸 `classifier`로 고른다 — `cnn` 0.25, `hsemotion` 0.9(E5 개발용 배우에서 고른 값). 분류기를 바꿔도 이미 받은 구간의 판정은 바뀌지 않는다.
  - 요약은 최근 18,000개(약 1시간)를 보관한다. 시각은 클라이언트 epoch ms이므로 같은 PC에서 돌리는 것을 전제로 한다.
  - 문장 끝의 마지막 0.2초 이하는 아직 요약이 도착하지 않아 판정에서 빠질 수 있다.
- **지속 시간(폴백, 졸업논문 방식)**: 확률 요약이 한 번도 들어오지 않았으면(구버전 클라이언트) `/set_emotion` 이벤트로 구간 안 감정별 지속 시간을 잰다. 구간 시작 전 마지막 이벤트는 2초 이내일 때만 쓰고, `NoFace`는 중립으로 본다.
- 현재 방식은 `GET /debug/backend`의 `tagging`(`mass`/`duration`), `classifier`, `w_neutral`로 확인한다.

## 합성

- `/tts`는 문장을 스레드 4개(`FACEVOX_TTS_WORKERS`)로 동시에 합성하고 원래 순서로 이어 붙인다. 네트워크(edge-tts) 단계만 병렬이고, 디코딩·PSOLA 후처리는 한 번에 하나씩 돌린다.
- (백엔드, 모드, 목소리, 문장, 감정, k) 조합의 결과를 최대 256개 캐시한다. 응답 헤더 `X-STAGE-Cache`에 캐시 적중 수가 나온다. 지연 측정처럼 캐시를 빼야 할 때는 `FACEVOX_TTS_CACHE=0`.
- 한 문장이 실패하면 그 문장만 한 번 다시 시도하고, 그래도 실패하면 502와 실패 문장 번호(`index`, 0부터)를 돌려준다. 재시도 간격은 0.3·0.6초이고 인증 실패(403)는 다시 시도하지 않는다.
- 입력 제한: 요청 64 KB, 대본 2,000자, 문장 30개. 형식이 틀리면 400 JSON.

## API

| 메서드 | 경로 | 요청 | 응답 |
|---|---|---|---|
| GET | `/` | – | 웹 UI |
| GET | `/get_config` | – | `{"server","ok","backend","mode","format","emotions"}` |
| POST | `/set_emotion` | `{"t": epoch_ms, "label": "Happy"|"NoFace", "tag": "", "confidence": 0.9}` | `{"status":"ok"}` (형식 오류 400) |
| POST | `/set_emotion_probs` | `{"t0", "t1", "n": 6, "probs": [7개, 0–1], "labels": [7개, 선택], "classifier": "cnn"}` | `{"status":"ok"}` (형식 오류 400) |
| POST | `/emotion/resolve_one` | `{"since_ms", "until_ms", "w_neutral"?}` | `{"tag","method","top","share","second","face_ratio","n_frames"}` |
| POST | `/tts` | `{"text": "문장.<행복> 문장.<슬픔>", "emotion": "중립", "intensity": 1.0, "mode"?: "D"|"DP"|"C", "format"?: "mp3"|"wav"}` | 오디오. 헤더 `X-STAGE-Timing`(JSON), `X-STAGE-Cache`. 실패 시 JSON(400/502, `index`) |
| POST | `/tts_segment` | `{"text", "emotion", "intensity", "mode"}` | 문장 하나의 WAV(미리 합성, 캐시에 저장) |
| POST | `/debug/segments` | `{"text", "emotion", "intensity"}` | `{"segments":[{"text","emotion","tagged","voice","speed","perf_text","params"}]}` |
| GET | `/debug/emo_history?limit=50` | – | `{"events":[...]}` (limit 1–2000) |
| POST/GET | `/face/status` | `{"t","fps","face","classifier","camera_on"}` | 표정 클라이언트 상태(`connected`, `age_s`, `camera_paused`) |
| GET/POST | `/face/control` | `{"camera_paused": true}` | 카메라 일시정지 플래그 |
| POST | `/face/clear` | – | 표정 기록 비우기 |
| GET | `/debug/backend` | – | 백엔드·모드·출력 포맷, 문장 태깅 방식(`tagging`, `classifier`, `w_neutral`) |

감정 태그는 `<행복> <슬픔> <분노> <놀람> <두려움> <중립>` 6가지. FER 라벨 Disgust는 분노로 매핑한다. 문장 사이에는 0.25초 쉼을 넣는다.
