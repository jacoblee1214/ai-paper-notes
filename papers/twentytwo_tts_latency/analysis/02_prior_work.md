# 02. 비교 대상과 측정 정의

## 1. 이 글과 비교한 서비스의 자체 지연 표기

글은 11개 음성을 같은 타이머("텍스트를 보낸 순간")로 쟀다고 합니다. 각 업체의 공개 지연 수치는 정의가 다르므로 그대로 섞을 수 없습니다(웹 검색 2회, 2026-12-10).

| 서비스 | 업체가 말하는 지연 | 정의(확인한 범위) | 출처 |
|---|---|---|---|
| ElevenLabs Flash v2.5 | 현재 방법론 페이지는 중앙값 약 100 ms(서버 측). 과거에는 "약 75 ms" | 네트워크 왕복과 앱 처리를 제외한 서버 쪽 지연. 공용 인터넷 왕복은 거리에 따라 20–200 ms라고 설명 | elevenlabs.io/docs/eleven-api/concepts/latency-methodology, .../concepts/latency |
| Cartesia Sonic 3.6 | 문서 첫 화면 90 ms 미만 | 모델 쪽 수치. 독립 벤치마크(Vapi Humanness Index)는 Sonic 3.5를 네트워크 포함 중앙값 128 ms로 보고 | docs.cartesia.ai, humannessindex.vapi.ai |
| Murf Falcon, Sarvam, Gnani, Smallest.ai, Fish, OpenAI | 확인하지 않음 | | |

읽는 법: Twenty2의 "서버 10–15 ms"는 업체 자체 표기와 같은 종류(네트워크 제외)입니다. 그런데 **업체 표기끼리의 비교(Twenty2 10 ms 대 ElevenLabs 75–100 ms 대 Cartesia 90 ms 미만)는 같은 하드웨어·같은 문장·같은 정의로 재지 않았다면 근거가 약합니다.** 글의 11개 비교는 네트워크를 포함해 같은 타이머로 쟀다는 점에서 이 문제를 피하려는 설계이고, 그래서 인용할 수치는 서버 10 ms가 아니라 비교 절의 TTFB·TTFA입니다.

## 2. 이 저장소의 관련 분석

- `specdec_illusion/`: 속도 주장이 **측정 조건**(같은 프롬프트 복제, 반복 없음, 평균 집계)에 따라 달라진다는 점검표. 이 글도 같은 점검 항목(표본 수, 반복, 집계, 같은 하드웨어 기준선)이 비어 있습니다.
- `llm_nondeterminism/`: 같은 입력에서도 실행마다 달라지는 값. 이 글에서는 같은 회사 중앙값이 7일 사이 TTFA 248→216, TTFB 74→43으로 움직였습니다(`03` §1).
- 이 저장소에 TTS·음성 논문 분석은 아직 없습니다. 축 6(효율)에서 "지연 정의와 보고 조건"의 사례 한 건으로 둡니다.

## 3. 자료 표

| 자료 | 주소 | 라이선스 | 비고 |
|---|---|---|---|
| Twenty2 블로그 | twentytwo.in/blog/fastest-text-to-speech-model/ | © 2026 Twenty2 Platform, All rights reserved | WebFetch로만 받음(Cloudflare). 그림·원문 문장은 게시하지 않음 |
| 코드·모델·가중치 | 없음 | | 비공개 서비스 |
| 원본 요청 로그 | 글에서 "kept"라고만 함 | | 공개 여부 불명 |
