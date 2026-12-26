# 02. 선행 연구와의 관계

## 1. 계보

- **FL 평가의 전통:** Tarantula 계열 스펙트럼 기반(Jones와 Harrold 2005), IR 기반, 학습 기반 FL은 정답 위치의 순위로 평가했습니다. LLM 기반 FL(AutoFL, SoapFL, FlexFL, LLM4FL, LocAgent, CoSIL, OrcaLoca)도 같습니다(§2.1, 표 1).
- **고정 파이프라인에서의 FL 하류 평가:** Agentless(Xia 외 2024)는 국소화, 수리, 검증을 분리합니다. RGFL, Townsend 외, Sepidband 외는 국소화를 바꿔 고정 파이프라인에서 수리를 봅니다(§2.2). 이 논문의 차별점은 FL 출력을 **에이전트가 탐색 중에 쓰는** 안내로 두고 6개 방법 x 3개 모델을 한 틀(mini-swe-agent)에서 비교한 것입니다.
- **에이전트에게 국소화·진단을 주는 연구:** SHERLOC(2606.24820)은 위치와 5필드 진단 소견을 SWE-agent·OpenHands에 주입합니다. 이 논문은 SHERLOC을 인용하지만 직접 비교하지 않습니다(표 1에서 평가 대상 FL 6종에 SHERLOC은 없음).
- **자기 수정의 "찾기 대 고치기":** Tyen 외(LLMs cannot find reasoning errors, but can correct them given the error location)의 구도, 곧 위치를 알려 주면 고치기가 는다는 구도의 코드 수리판입니다.

## 2. 가까운 대안과의 차이

| 연구 | 안내의 출처·정오 | 이 논문과 다른 점 |
|---|---|---|
| SHERLOC | 자기 FL(위치 + 진단), Shuffled(무관 진단) 통제 | 진단 품질 통제가 있고 수리 모델 5종 10셀. 이 논문은 위치 안내만이고 틀린 팔이 없음 |
| Agentless | FL이 파이프라인 안의 고정 단계 | 에이전트가 안내를 무시·검증할 수 있는지가 이 논문의 질문 |
| PROBE(debugging_debuggers) | 실패 뒤 진단, 같은 첫 실패 257건 | 이 논문은 첫 시도 전 안내. 진단 정오는 둘 다 조작하지 않음 |
| XYEval | 사용자의 확신 있는 틀린 제안(조작) | 조작된 틀린 안내. 이 논문은 자연 발생한 틀린 위치뿐 |
| Fu 외 MIRAGE(blind_following) | 맞음/틀림/없음 세 팔, 시작 전 안내 | 이 논문에는 틀림 팔이 없음 |
| Loc2Repair(2606.30963) | 파일 수준 힌트, GitHub 이슈 | 이 논문은 메서드 수준과 테스트 기반을 더 다룸 |

## 3. 이 저장소의 관련 분석

- `sherloc/`: 위치 + 진단 소견 주입, 틀리게 만든(Shuffled) 통제. 이 논문의 "위치만 주면 이득이 작다"와 방향이 같고 SHERLOC의 "진단을 더하면 이득이 있다"는 이 논문 RQ3의 "원인 설명을 더하면 이득이 크다"와 같은 방향입니다. 단 SHERLOC의 진단은 자기 생성, 이 논문의 원인 설명은 정답 패치에서 만든 오라클입니다.
- `self_repair/`: 이득이 피드백 품질에 달려 있다는 결과와 이 논문의 "FL 정확도와 이득이 일관되지 않음"이 부딪히는 듯 보이나, 이 논문은 정확도를 조작하지 않았습니다.
- `error_location_correction/`: 오라클 위치를 주면 수정이 좋아지고 무작위 위치는 해로움. 이 논문의 금 안내 결과(표 5)와 같은 방향이지만 증가폭이 작고(LR-issue에서 +4pp) 이 논문에는 무작위·틀린 위치 팔이 없어 표 6 대비는 없습니다.
- `debugging_debuggers/`: 실패 뒤 진단 주입(PROBE). 진단 정오 미조작이라는 점이 같습니다.
- `buck_stops/`: 귀인된 단계만 반성. 맞는 귀인 하나뿐.
- `agentless/`, `swe_agent/`: 이 논문이 쓰는 수리 틀(mini-swe-agent)의 선조와 고정 파이프라인 대안.
- 에이전트 평가 통계의 기준: 단일 실행, 군집 구조, 짝 검정 한계는 `swebench_test_overfitting/`, `utboost/`의 숨은 테스트 오라클 논의와 함께 읽습니다.

## 4. 자료 표

| 자료 | 상태 |
|---|---|
| 논문 PDF | arXiv v1, 0.7 MB, `paper/paper.pdf` |
| 코드·궤적·결과 | 없음(논문에 링크 없음, GitHub 검색 0건, 2026-12-26) |
| 라이선스 | arXiv 비독점 배포 라이선스(CC BY 아님) |
| 모델 | GPT-5.6 Luna(OpenAI API), DeepSeek-v4 Flash(MIT 가중치와 API), Gemini 3.1 Flash Lite(Google API) |
| 벤치마크 | SWE-bench Verified, Defects4J v3.0.1, SWE-bench Multimodal, SWE-bench Pro 버그 부분집합. LR-issue와 버그 원인 설명은 저자가 생성했고 공개 여부 불명 |
