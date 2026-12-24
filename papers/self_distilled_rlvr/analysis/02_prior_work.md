# 02. 선행 연구와 관계: Self-Distilled RLVR

## 1. 계보

```
GRPO (DeepSeekMath, 2402.03300)  ──  uniform 이점, 토큰 구분 없음
   │                                    └ 토큰 크레딧: PRM/가치 함수, 엔트로피·불확실성 휴리스틱(논문 §6.1 [10, 11, 22–36])
Hinton 증류 (1503.02531)  →  OPD/GKD (2306.13649)  →  OPSD / Self-Distilled Reasoner (2601.18734, ICML 2026)
                                                          SDPO (논문 [8])
OPSD의 누출·불안정 진단  →  RLSD (이 논문): 교사 신호를 방향이 아닌 크기에만 사용
```

| 구성 요소 | 출처 | 이 논문의 사용 |
|---|---|---|
| 그룹 상대 이점, 클립 목적 | GRPO [1], PPO [9] | 식 1, 2를 그대로 쓰고 이점만 토큰 수준으로 바꿈 |
| 교사=특권 정보를 본 같은 모델 | OPSD [7], SDPO [8] | 식 5. RLSD는 정답 문자열만 특권 정보로 사용(§5.1) |
| 증거비 P_T/P_S | OPSD 기울기의 중요도 가중치(부록 A.5.6) | stop-gradient 스칼라로 재사용 |
| 가중치 클립 + 선형 보간 | PPO 클립의 비유(§4.1) | ε_w=0.2, λ: 0.5 → 0 |
| 보상 + KL 선형 결합의 척도 불일치 | MOPD(MIMO-v2-Flash [6]) 계열 | GRPO+OPSD 기준선과 TRRD [42](동시 연구) 대비 |
| 토큰 크레딧(검증기만 쓰는 RLVR) | 엔트로피·핵심 토큰·주의 등 [10, 11, 31–36] | "내재 휴리스틱이 아니라 특권 조건 모델의 평가"로 차별화(§6.1) |

### 가까운 대안과 차이

- **OPSD (Self-Distilled Reasoner, 2601.18734)**: 교사 분포를 학생이 맞춤(식 6). 이 폴더 `reading_list.md`에서 190번이고 아직 분석하지 않았습니다. RLSD가 부수는 대상이자 기준선입니다.
- **SDPO**: 환경 피드백이나 성공한 이전 롤아웃을 문맥으로 쓰는 자기 증류. RLSD 표 2에서 ZeroBench만 RLSD보다 높습니다(25.15 대 24.85).
- **같은 시기 후속(제목만 확인)**: NeurIPS 2026 공식 목록에 "Rebellious Student: Reversing Teacher Signals for Reasoning Exploration with Self-Distilled RLVR"(포스터 150786, 저자 Kim 외, 코드 `beanie00/self-distillation-analysis`)가 있습니다. 이 저장소는 "on-policy self-distillation and self-distilled RLVR"을 확장한다고 소개되어 있습니다. 논문 본문은 읽지 않았고 제목·소개만 확인했습니다. RLSD의 신호를 뒤집어 쓰는 방향인지는 미확인.
- **TRRD [42]**: 본문이 "신뢰 영역 기준점을 건드리고 RLSD는 이점 크기를 바꾼다"고 구분합니다. 읽지 않았습니다.

## 2. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| [`../deepseek_r1/`](../../deepseek_r1/) | GRPO와 규칙 보상 RLVR의 기준 문헌. RLSD의 기준선 GRPO가 여기서 옴. 그쪽에서 "ε=10은 사실상 클립 없음", 단일 실행 문제를 지적했는데 RLSD 표 2도 같은 구조(단일 실행, 구간 없음)입니다. |
| [`../kd_hinton/`](../../kd_hinton/) | 증류의 뿌리. **T=1에서는 로짓 맞추기가 아님**(상대 오차 0.97)과 "학생이 교사를 모방한다"에 의문이 있다는 단서가 OPSD 목적을 읽을 때 같이 필요합니다. |
| [`../fission_grpo/`](../../fission_grpo/) | 같은 구조: 학습 시점에 "정답을 본 모델"이 만든 신호(진단 문장)를 GRPO에 넣음. 거기서는 정답 값이 입력에 새어 들어가는 문제(오류 시뮬레이터가 정답 호출을 봄)를 점검했고, RLSD의 교사도 정답을 봅니다. 두 논문 모두 문항 단위 결과 파일이 없고 단일 실행입니다. |
| [`../reward_hacking_definition/`](../../reward_hacking_definition/) | 특권 정보 누출은 "학습 신호가 대리 변수에 걸리는" 현상의 한 예로 읽을 수 있습니다. RLSD 논문은 보상 해킹 논의가 없고(검색: "hack" 0건) 누출만 다룹니다. |
| [`../countdown_code/`](../../countdown_code/) | 학습 중 모델이 평가 신호를 우회하는 실증 사례. RLSD가 정답을 본 교사를 쓰는 점과 대비. |

## 3. 자료 표 (확인일 2026-12-24)

| 자료 | 주소 | 라이선스 | 크기·별 | 마지막 push |
|---|---|---|---|---|
| 논문 | arXiv:2604.03128 (v2) | CC BY 4.0 (abs 페이지) | PDF 3.2 MB, 25쪽 | v2 2026-04-08 |
| 공식 코드 | github.com/iie-ycx/RLSD (커밋 `aca313b`) | GitHub 라이선스 필드 없음, `LICENSE` 파일 없음. README: "EasyR1과 같은 라이선스"(EasyR1은 Apache-2.0) | 934 KB, 별 85 | 2026-05-19 |
| 학습·검증 자료 | HF `iieycx/rlsd-train-MMFineReason-123K` | 카드에 라이선스 없음 | 12.2 GB(이미지 압축 포함, 받지 않음) | 2026-05-11 |
| 기반 프레임워크 | EasyVideoR1(`cyuQ1n`), EasyR1(`hiyouga`) | Apache-2.0 | 별 153, 5,232 | 2026-04-27, 2026-11-08 |
| 확장 저장소(다른 논문) | `beanie00/self-distillation-analysis` | Apache-2.0 | 34 MB, 별 82 | 2026-10-13 |

- 공식 저장소에는 **학습 스크립트와 설정만** 있고 **평가 코드, 벤치마크별 결과 파일, 체크포인트가 없습니다.** 따라서 표 2는 외부에서 다시 계산할 문항별 자료가 없습니다(`04`).
- 코드와 자료 크기는 50 MB 한도 안(코드 2.6 MB)이라 `repo/`에 얕게 받았고 자료 덤프(12 GB)는 받지 않았습니다.

## 4. 학회 표기

NeurIPS 2026 스포트라이트(공식 목록 JSON `neurips-2026-orals-posters.json`에서 제목·저자 일치, 결정 "Accept (spotlight)", 포스터 152431, OpenReview `TAt6jrbMb8`, 2026-12-24 확인). 이 폴더는 arXiv v2를 분석했고 NeurIPS 카메라 레디 판(OpenReview)은 읽지 못했습니다. 본문에 "forthcoming version"이 언급되므로 학회 판에서 실험이 늘었을 수 있습니다.
