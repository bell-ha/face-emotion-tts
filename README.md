# STAGE

**S**entence-wise **T**one **A**daptation **G**uided by facial **E**xpressions — 웹캠 표정으로 문장마다 감정을 연출하는 실시간 감정 음성 합성

Real-time facial expression-driven emotional TTS (MediaPipe + CNN/HSEmotion + edge-tts / OpenAI TTS, offline final voice with Qwen3-TTS)

창작자가 대본을 쓰며 짓는 표정을 문장마다 감정 태그로 제안하고, 창작자가 확인·수정한 감정으로 음성을 들려주는 도구입니다. 핵심 생각은 **표정이 대본 음성의 문장 감정 입력이 될 수 있다**는 것입니다. 같은 대사를 장면에 따라 다른 감정으로 연출하려는 의도는 글에 드러나지 않지만 표정에는 드러납니다.

음성은 두 갈래로 만듭니다.

| 갈래 | 용도 | 엔진과 방식 |
|---|---|---|
| A. 편집기 미리 듣기 | 쓰면서 바로 듣기(실시간) | edge-tts(SSML) 또는 OpenAI + PSOLA 운율 처리. `app/`에 들어 있음 |
| B. 최종 음성 | 청취 평가용(오프라인) | Qwen3-TTS 감정 지시문 + 슬픔·분노만 약한 PSOLA. 문장당 1–7초가 걸려 아직 편집기에 넣지 않음([E6](experiments/E6_listening/README.md)) |

## 폴더 안내

| 폴더 | 무엇이 있나 |
|---|---|
| `app/` | **실제 프로그램.** 표정 인식(`face/`), 음성 합성 서버와 웹 화면(`tts/`), 자동 테스트(`tests/`) |
| `experiments/` | **논문 실험.** 폴더마다 README에 방법과 결과 수치가 있음 |
| `paper/` | **논문 파일.** 학사 졸업논문 최종본 PDF. 이를 확장한 학술지 원고는 투고 준비 중이라 올리지 않음([paper/README.md](paper/README.md)) |
| `docs/` | **메모.** 졸업논문 검토와 인용 수정안 |
| `assets/` | 졸업논문 때 만든 그림과 감정별 음성 샘플 |
| `data/` | 데이터셋, 모델, 캐시 같은 큰 파일 (git 제외, 다시 받거나 만들 수 있음) |

```
face-emotion-tts/
├── app/
│   ├── face/      # 표정 인식: MediaPipe 얼굴 검출 + CNN(FER2013, 7개 감정; 선택 HSEmotion) + EMA/히스테리시스/Hold-Time 안정화
│   ├── tts/       # Flask 서버 + 웹 UI: 감정 태깅, 합성(OpenAI 또는 edge-tts), 운율 후처리(prosody.py)
│   └── tests/     # pytest
├── experiments/
│   ├── E1_face-recognition/       # 표정 인식 정확도·속도
│   ├── E2_emotion-stabilization/  # 감정이 흔들리지 않게 잡는 안정화
│   ├── E3_emotional-speech/       # 감정 음성 표현력 (E3b: 감정 강도 조절, E3c: 재합성 변동·남성 화자)
│   ├── E4_system-latency/         # 전체 시스템 지연 시간(병렬·미리 합성), 웹 UI 캡처, 구조도
│   ├── E5_improvements/           # 개선한 안정화·문장 태깅, 다른 FER 모델 비교
│   ├── E6_listening/              # 청취 평가 설계와 도구, 최종 음성(Qwen3-TTS) 합성
│   └── E7_input_methods/          # 감정 입력 방식 비교(글 기반 추정 대 표정), 표정→청취자 전달률
├── paper/
│   ├── 1_thesis/        # 학사 졸업논문 최종본 PDF
│   └── README.md        # 논문 상태 안내
├── docs/
│   └── research/    # 졸업논문 검토, 인용 수정안
├── assets/
│   ├── figures/     # 졸업논문 그림 (학습 곡선, 감정별 캡처, 웹 UI 등)
│   └── audio/       # 감정별 합성 샘플
└── data/            # (git 제외) 데이터셋·모델·캐시
```

## 파이프라인

1. `app/face/face_emotion.py`가 웹캠(또는 영상 파일) 프레임에서 얼굴을 찾고 7개 감정을 분류
2. 감정이 안정적으로 바뀌면(EMA + 히스테리시스 δ=0.5 + Hold-time) `POST /set_emotion`으로 서버에 전송(화면 표시용), 0.2초마다 원시 확률 평균을 `POST /set_emotion_probs`로 전송
3. 웹 UI에서 문장 끝(`.` `!` `?`)을 입력하면, 그 문장 구간의 확률 질량(중립 억제 가중치 적용)이 가장 큰 감정 태그(`<행복>` 등)가 붙음(`/emotion/resolve_one`). 확률 요약이 없으면 `/set_emotion` 이벤트의 지속 시간으로 정하는 졸업논문 규칙으로 폴백한다. 근거: `experiments/E5_improvements`
4. 태그가 붙는 순간 그 문장을 `POST /tts_segment`로 미리 합성해 캐시에 넣는다. **음성 만들기**(`POST /tts`)는 남은 문장만 동시에 합성하고(기본 4개, `FACEVOX_TTS_WORKERS`) pydub으로 이어 붙인다. 모든 문장이 미리 합성돼 있으면 재생까지 약 0.1초, 마지막 문장을 막 쓴 직후에는 약 1.5초가 걸린다(edge-tts, `experiments/E4_system-latency`)

## TTS 백엔드

| 백엔드 | 조건 | 감정 표현 |
|---|---|---|
| `openai` | `OPENAI_API_KEY`가 있을 때(auto) | gpt-4o-mini-tts에 감정 지시문을 `instructions`로 전달 + `speed`. gpt-4o-mini 문장부호 연출 사용 |
| `edge` | 키가 없을 때(auto) | edge-tts `ko-KR-SunHiNeural` + rate/pitch/volume 프리셋. `app/tts/prosody.py`가 있으면 parselmouth(PSOLA) 운율 후처리까지 적용 |

`TTS_BACKEND=openai|edge|auto`로 강제할 수 있다. edge-tts는 Microsoft 온라인 서비스라 **API 키는 필요 없지만 인터넷 연결은 필요**하다. 그 밖의 환경변수: `FACEVOX_PORT`(기본 5000), `FACEVOX_PROSODY_MODE`(`D`=프리셋+PSOLA, `C`=프리셋만, `DP`=D-psola), `FACEVOX_INTENSITY`(감정 강도 k 기본값, 웹 UI 슬라이더로도 조절), `FACEVOX_REWRITE=0`(OpenAI 연출 끄기).

## 실행

Python 3.10–3.11. MP3 출력에는 ffmpeg가 필요하다(없으면 WAV로 내보냄). edge 백엔드는 **edge-tts 7.3.1 이상**이 필요하다(7.2.8은 2026-11부터 서비스 인증 실패로 합성되지 않음).

### macOS

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r app/tts/requirements.txt -r app/face/requirements.txt
brew install ffmpeg            # 선택

# 1) TTS 서버 — 키 없으면 자동으로 edge 백엔드
python app/tts/app.py              # → http://127.0.0.1:5000  (localhost 대신 127.0.0.1 사용)

# 2) 표정 인식 (다른 터미널). 카메라 권한: 시스템 설정 > 개인정보 보호 및 보안 > 카메라
python app/face/face_emotion.py
python app/face/face_emotion.py --video demo.mp4 --realtime   # 웹캠 대신 영상 파일
python app/face/face_emotion.py --classifier hsemotion          # 선택: HSEmotion(ONNX 가중치 필요, app/face/README.md)
```

> macOS 12 이상에서는 AirPlay 수신 모드가 5000번 포트를 쓰므로 `http://localhost:5000`이 AirPlay(403)로 연결될 수 있다. `127.0.0.1`로 접속하거나 `FACEVOX_PORT=5050`처럼 포트를 바꾸면 된다(이때 `face_emotion.py --server http://127.0.0.1:5050`).

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r app\tts\requirements.txt -r app\face\requirements.txt
winget install ffmpeg          # 선택
python app\tts\app.py
python app\face\face_emotion.py
```

### OpenAI 백엔드 사용(선택)

`app/tts/.env` 또는 저장소 루트 `.env`에 `OPENAI_API_KEY=sk-...`를 넣으면 자동으로 OpenAI 백엔드가 선택된다.

### 테스트

```bash
python -m pytest app/tests -q     # 115개: 태그 파서, 지속 시간·확률 질량 태깅, 입력 검증, 동시성, 병렬 합성·캐시, 백엔드 선택·오류 분류, Flask 엔드포인트(합성은 mock), E5 참조 구현과의 동등성
```

## 실험

`experiments/` 아래 폴더마다 README에 목적, 절차, 실제 수치, 한계, 재현 명령이 있다.

| 실험 | 내용 |
|---|---|
| E1 | FER 평가(정확도·속도) |
| E2 | 시간적 안정화 |
| E3 | 감정 음성 렌더링(E3b 감정 강도, E3c 재합성 변동·남성 화자, E3d OpenAI, E3e 대사형 문장, E3f 운율 처리 개발) |
| E4 | 시스템 지연(병렬·미리 합성), 웹 UI 캡처, 구조도 |
| E5 | 개선한 안정화·확률 질량 문장 태깅, FER 모델 교체(HSEmotion) |
| E6 | 청취 평가 설계와 도구, 최종 음성 합성 |
| E7 | 글 기반 추정과 표정 태그 비교, 표정에서 청취자까지의 전달률 |

연기 영상(RAVDESS)으로 평가했으며, 대본을 쓰는 창작자를 대상으로 한 사용성 평가는 아직 하지 않았다.

## 데이터와 모델의 이용 조건

| 항목 | 조건 |
|---|---|
| FER2013 | 연구용 공개 데이터(원 Kaggle 대회) |
| RAVDESS | CC BY-NC-SA 4.0. 원 영상과 프레임은 저장소에 싣지 않고 수치만 쓴다 |
| HSEmotion 가중치 | 코드는 Apache-2.0, 학습 데이터 AffectNet은 연구용 라이선스 |
| edge-tts | LGPL-3.0 오픈소스 도구. Microsoft 온라인 음성 서비스를 호출한다 |
| Qwen3-TTS | 공개 가중치(Apache-2.0). 개인 컴퓨터에서 오프라인으로 실행하며 저장소에 싣지 않는다(`data/third_party/`, git 제외) |
| 표정 사진(`assets/figures`) | 제1저자 본인 사진 |

상업적으로 쓰려면 이용 약관이 허용하는 TTS와 데이터로 바꿔야 한다.

## 라이선스

소스 코드(`app/`, `experiments/**/scripts/`)는 [MIT 라이선스](LICENSE)를 따른다. 학사학위논문 PDF(`paper/`), 표정 사진(`assets/figures`), 학습된 모델 가중치(`app/face/face_emotion.h5`, FER2013으로 학습), 데이터에서 나온 결과물은 이 라이선스에 포함되지 않으며, 위 표의 원 데이터 조건을 따른다.

## 출처

이종하, 「실시간 표정 인식을 이용한 감정 기반 TTS 보컬 합성 시스템 연구」, 단국대학교 뮤직테크놀러지&컴퓨터음악작곡 전공 학사학위논문, 2025. (지도교수: 구자환)
