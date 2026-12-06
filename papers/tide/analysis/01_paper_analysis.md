# 01. 논문 분석: TIDE (arXiv:2602.02196, EMNLP 2026 본회의)

## 0. 판본과 학회

| 항목 | 내용 |
|---|---|
| 분석한 판 | ACL Anthology PDF(25쪽, 쪽 14705–14729, 2026-12-06 내려받음). `paper/paper.pdf`로 커밋 |
| 학회 | EMNLP 2026 본회의. `https://aclanthology.org/2026.emnlp-main.639/`에서 제목과 저자 10명(Hang Yan, Xinyu Che, Fangzhi Xu, Qiushi Sun, Zichen Ding, Kanzhi Cheng, Jian Zhang, Tao Qin, Jun Liu, Qika Lin)을 PDF와 대조해 확인. Proceedings of the 2026 EMNLP, 부다페스트, 2026-10-24~29, DOI 10.18653/2026.emnlp-main.639 |
| arXiv | v1(2026-02-02, 29쪽)과 v2(2026-02-03, 29쪽). 제목은 세 판 모두 같음. v1과 v2의 텍스트 차이는 첫 저자 동등 기여 표시(`*`) 하나뿐(문장 비교) |
| 더 늦은 판 | Anthology 판(2026-10). arXiv 두 판은 `.scratch/`에만 둠 |

**Anthology 판과 arXiv v2의 차이(문장·숫자 비교).** 표 1(SR·AUV)과 표 2(LR)의 수치는 같다. Anthology 판이 더한 것: Limitations와 Ethics 절(AI로 글과 코드를 다듬었다고 밝히고 코드·데이터를 MIT로 공개하겠다고 씀), 부록 B.3 "Time to 50% success"(표 5), B.4 정성 분석(AlfWorld·WebShop 실패 100건 수동 점검), B.9 CLIP 임계값 민감도(표 8), 서론의 "lightweight"와 "TIDE operates on trajectory logs for AUV and LR, while MI requires a simple memory-removal evaluation protocol". arXiv v2에만 있던 것: 부록 B.4의 행동 엔트로피 분석 서술 중 "loop actions are significantly associated with overconfidence"(Anthology 본문은 "most loops stem from over-confidence"로 약화, Figure 3(b)와 그 해석은 남음), 부록 표·그림 번호가 다르다(arXiv v2는 표 3이 OSWorld, Anthology는 표 3이 AndroidWorld 등 표). 즉 결론의 수치 근거는 같고 주장 서술과 부록 구성만 바뀌었다.

공식 코드: `github.com/yayayacc/TIDE`(별 18, 라이선스 파일 없음, 마지막 push 2026-08-01, 커밋 `02bf8f5`, 1.6 MB). 궤적·결과 파일은 공개되지 않았다. 과제 정의 파일(`data/`)과 실행 스크립트·분석 코드만 있다.

## 1. 문제

- 주장: LLM 에이전트가 환경과 여러 턴 상호작용하며 나아지는 과정(저자들의 용어 Test-Time Improvement, TTI)을 최종 성공률(SR) 하나로 보면 (a) 일찍 푼 것과 늦게 푼 것이 구분되지 않고, (b) 틀린 행동 뒤에 행동을 바꾸는지와 같은 행동을 반복하는지가 구분되지 않으며, (c) 쌓이는 작업 기억(작업 내 대화 이력)이 도움인지 짐인지 알 수 없다(§1, RQ I–III).
- 제안: 궤적에서 계산하는 세 지표. **AUV**(식 1), **LR**(식 2–4, 알고리즘 1), **MI**(식 5).
- **용어 주의.** 이 논문의 "TTI"는 한 과제 안의 다중 턴 상호작용에서의 진행 양상이다. 재시도, 반성(Reflexion류), 외부 기억 같은 "테스트 시 개선 방법"을 같은 예산에서 비교하는 논문이 **아니다.** 비교 대상은 모델(17개)이고, 방법 개입은 MI의 "이력 제거" 절제 하나뿐이다(§3.3). 따라서 "방법 간 같은 호출 수 비교"에 해당하는 실험은 없다(`03` §7).

## 2. 방법: 지표 정의

### 2.1 설정 (§2, 부록 C.1)

POMDP `M=<S,A,O,F,R,g>`, 궤적 `τ=[o0,a0,...,oT]`, `R(τ)→{0,1}`(목표 도달 여부). 환경 5개와 과제 수(부록 C.1): BlocksWorld 100, FrozenLake 100, Sudoku 100, AlfWorld 140(in-distribution), WebShop 500. 모델 17개(비사고 11, 사고 6). 온도 0.7, top-p 1.0, 사고 노력은 medium(부록 C.8). GUI 환경(AndroidWorld, OSWorld, WindowsAgentArena)은 기존 궤적의 사후 분석(§4.2).

### 2.2 AUV (식 1, §3.1)

`P_t` = "처음 t턴 안에 푼 과제의 누적 비율"(§3.1 본문). 평가 창 `[0, t_max]`에서 사다리꼴 적분을 `t_max`로 나눔:

`AUV = (1/t_max) Σ_{t=0}^{t_max−1} (P_t + P_{t+1})/2`  (식 1)

`t_max`는 "에이전트들의 성능 포화점"을 보고 환경마다 경험적으로 정함: 20, 30, 20, 60, 15(부록 C.4, 그림 8). 부록 A는 AUV를 한계 이득의 가중합으로 다시 쓰고(보조정리 1, `w(k)=t_max−k−0.5`), 같은 최종 SR이어도 이른 이득이 더 큰 AUV를 준다(명제 1), AUV 추정량이 과제 수 N에 대해 비편향이고 분산이 O(1/N)(명제 2)이라고 증명한다. 검산 결과는 `03` §1.

### 2.3 LR (식 2–4, 알고리즘 1, §3.2, 부록 C.3)

궤적을 잠재 환경 상태 위의 경로로 보고, 같은 상태로 돌아오는 순환 `l_ij`(안에 하위 순환이 없고 `s_i=s_j`)를 `L_cycle`로 정의(식 2). 같은 순환을 **연속으로** 반복한 것을 `L_loop`(식 3). `LR = Σ_{l_ij∈L_loop}(j−i) / 전체 행동 수`(식 4). 환경 상태는 텍스트 환경에서 "정확한 문자열 일치"(부록 C.3), GUI에서는 CLIP(ViT-B/32) 화면 임베딩 코사인 유사도가 임계값 0.999 이상이면 같은 상태(§4.2, 표 8은 0.999–0.90). 판정에 LLM을 쓰지 않는 결정적 계산이고, 사람 라벨과의 일치(κ)는 없다. 부록 B.4가 AlfWorld·WebShop 실패 100건을 수동으로 점검해 루프 원인을 분류하지만(계획 42·51%, 기억 회상 40·23%, 접지 18·26%) 주석자 수와 일치도는 없다.

### 2.4 MI (식 5, §3.3)

`MI = AUV_w/memory − AUV_w/o memory`. "w/o memory"는 에이전트에게 과제 설명과 현재 관측만 주고 이전 궤적을 숨기는 입력 개입. 즉 MI는 이 논문에서 **유일하게 조작하는 변수**다. 공식 스크립트의 두 번째 실행 설정이 `HISTORY_WINDOW_SIZE=0`이다(`04` D6).

## 3. 실험 결과와 위치

| 주장 | 근거 위치 | 내용 |
|---|---|---|
| AUV가 SR이 못 구분하는 것을 구분한다 | §3.1, 그림 2, 표 1, 표 4 | AlfWorld에서 DeepSeek-V3.2와 Gemini 2.5 Pro의 SR이 0.807로 같고 AUV는 0.590 대 0.629. 표 4는 "모든 모델 쌍 중 SR(A)≥SR(B)이고 AUV(A)≤AUV(B)"인 25쌍 |
| TTI 성패는 에이전트-환경 조합에 달렸다 | §3.1 | Llama-3.3-70B가 BlocksWorld에서 Qwen3-30B-A3B보다 SR 96 대 64로 높으나 FrozenLake·Sudoku에서는 44 대 61, 40 대 77로 뒤집힘 |
| 루프는 널리 관찰되고 낮은 AUV와 함께 나타난다 | §3.2, 표 2, 그림 3(a) | Qwen3-4B-Instruct FrozenLake LR 32.0%, Mistral-7B 51.0·63.3% 등. 그림 3(a): 모델 4개, 점은 과제 하나(8회 반복해 AUV를 만듦), "statistically significant inverse relationship"(검정·계수 없음) |
| 루프는 과신에서 온다 | §3.2, 그림 3(b) | 루프 행동의 행동 엔트로피가 낮음(BlocksWorld·Sudoku, 3개 모델) |
| 작업 기억이 해로울 수 있다 | §3.3, 그림 4(a), 표 7 | FrozenLake에서 모델 17개 중 7개가 MI<0(Phi-4-reasoning −21.9). 창 크기 포화(부록 B.6, 그림 6), 요약도 도움이 안 됨(표 6) |
| 실패한 AlfWorld 궤적은 기억 회상 지연이 긴 꼬리를 가진다 | §3.3, 그림 4(b), 부록 C.5 | 회상 지연 = 과제 관련 객체를 마지막으로 본 뒤 상호작용까지의 턴 수(식 19–20) |
| 대형 모델이 기준선, 테스트 시간 확장만으로는 부족 | §4.1, 그림 5·7 | gpt-oss-120b가 AlfWorld에서 사고형이면서 SR 50.7(표 1) |
| GUI 궤적에서도 루프가 흔하다 | §4.2, 표 3, 표 9 | 기존 로그 사후 분석. OSWorld에서 루프 궤적의 AUV가 낮고 Claude3.7-Sonnet만 6.9 대 9.0으로 유지 |

## 4. 한계 (저자 서술과 우리 판단)

- 저자(Limitations): 단일 에이전트만, 되돌릴 수 없는 환경(보드 게임)에서는 LR 해석이 어렵다.
- 우리 판단: (1) 결과가 모델 비교의 단일 실행 표(과제 100–500개)이고 구간·검정이 없다(`03` §2–§5). (2) AUV는 성공률과 "풀린 과제의 평균 첫 성공 턴"의 곱이라 새 정보는 후자 하나다(`03` §1). (3) LR과 AUV의 연관은 정의상 겹치고, 길이·난이도를 통제한 분석이 없다(`03` §6). (4) MI의 "음수" 대부분은 표본 오차 안이다(`03` §8). (5) 알고리즘 1의 의사코드는 길이 2 이상 주기를 세지 못한다(`04` D2).
