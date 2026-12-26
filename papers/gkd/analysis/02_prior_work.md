# 02. 선행 연구와 계보: GKD (arXiv:2306.13649)

이후 문헌은 **arXiv 초록까지만** 읽었습니다(본문 미확인). 웹 검색 0회, arXiv API(curl)와 `gh api`만 썼습니다.

## 1. 계보

1. **고전 증류.** Buciluǎ 외(2006) 모델 압축 → Hinton 외(2015) 소프트 라벨 증류(`../kd_hinton/`, 식 (3)의 토큰 단위 일반화) → DistilBERT(Sanh 외 2019, 토큰 분포 증류를 LM에 적용) → 시퀀스 수준 KD(Kim & Rush 2016, 교사 생성물을 정답처럼 SFT). 논문 §1, §5.
2. **노출 편향과 모방 학습.** Bengio 외(2015) scheduled sampling, Ranzato 외(2015), Pomerleau(1991) → DAgger(Ross 외 2011, 전문가가 학생 방문 상태에 라벨). 논문은 "자기회귀 KD = 상호작용 전문가가 있는 모방 학습"이라는 대응을 새 관점으로 제시합니다(§1, §3.1). 이 대응에서 GKD의 λ=1 손실은 DAgger의 "학생 롤아웃 + 교사 토큰 라벨"과 같은 구조입니다(`03` §1.2가 이를 열거로 확인: 온정책 정방향 값은 어느 시퀀스 KL도 아님).
3. **가장 가까운 선행.** ImitKD(Lin 외 2020, arXiv:2009.07253, "Autoregressive Knowledge Distillation through Imitation Learning", 2020-09): 학생·고정 데이터에서 시퀀스를 섞고 토큰 순방향 KL. 논문은 ImitKD를 "GKD의 순방향 KL, λ≤0.5, 비증가 스케줄" 사례로 보고 순수 온정책(λ=1), 다른 발산, RL 결합, 약 26배 큰 학생으로 확장했다고 서술합니다(§5). f-distill(Wen 외 2023, arXiv:2307.15190): 총변동 거리로 시퀀스 수준 증류, GKD의 λ=0.5 총변동 사례로 서술(§5).
4. **동시기.** MiniLLM(Gu 외, arXiv:2306.08543): 시퀀스 수준 역 KL을 정책경사로 최적화(분산·보상 해킹·길이 편향 완화 기법 사용), ICLR 2024 포스터(iclr.cc 2024 목록에서 제목 `MiniLLM: Knowledge Distillation of Large Language Models` 확인, 현재 arXiv 제목은 `MiniLLM: On-Policy Distillation of Large Language Models`로 바뀌었음). GKD가 안정성을 근거로 대비하는 대상입니다(§5). `03` §2.3은 두 방법의 기울기 차이가 정확히 미래 항임을 보입니다.
5. **RL 결합의 선행.** RLEF(Roit 외 2023, arXiv:2306.00186, 텍스트 함의 보상)와 RLHF의 초기 정책 대비 KL 정규화. GKD는 정규화 대상을 초기 정책에서 교사로 바꿉니다(식 (5), §3.2). 이 분석은 Roit 외를 읽지 않았습니다.

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 이 논문의 몫 |
|---|---|---|
| 토큰 단위 분포 증류 | Hinton 외 2015, Sanh 외 2019 | 식 (2)–(3) 형식화(1/L_y 평균 포함) |
| 학생 롤아웃에 교사 라벨 | DAgger(Ross 외 2011), ImitKD(Lin 외 2020) | λ=1 순수 온정책과 LM 규모(T5 77M–800M 학생, 3B 교사) |
| 일반화 JSD(β) | Huszár 2015(극한), Jensen–Shannon | 증류 손실로 도입, β를 0.1, 0.5, 0.9로 비교 |
| 역 KL로 모드 추구 | Le 2017 노트(그림 A.16), MiniLLM | 토큰 단위로 적용, 시퀀스 수준 정책경사는 쓰지 않음 |
| 표본 추출 미분 안 함 | 모방 학습의 표준 | 안정성·효율 정당화(§3.1), 버리는 항의 형태는 `03` §2.4 |
| RL + 증류 동시 | RLEF, RLHF 정규화 | 식 (5), α 트레이드오프(그림 5) |
| 자기 증류 | Yim 외 2017 | 부록 A.1(FLAN-T5-large) |

## 3. 이후 문헌에서 이 논문이 쓰인 곳 (arXiv 초록 수준)

| 논문 | 초록이 말하는 것 | 이 논문과의 관계 |
|---|---|---|
| DistillSpec (Zhou 외, arXiv:2310.08461, ICLR 2024 포스터 ✓ iclr.cc 목록에서 제목 일치) | 투기적 디코딩의 초안 모델 정렬에 증류를 쓰고, **초안 모델의 온정책 데이터 생성**과 **과제·디코딩에 맞춘 발산**이 두 핵심 설계라고 보고. 10–45% 속도 향상 | GKD 저자 중 2명(Zhou, Agarwal)이 겹침. GKD §5가 "GKD를 적용한 사례"로 인용(preprint) |
| MiniLLM (arXiv:2306.08543, v6) | 순방향 KL을 역 KL로 바꾸고 온정책 최적화(정책경사)를 유도. 지시 따르기에서 정밀도·교정·긴 글 생성이 낫다고 보고, 120M–13B | 동시기 비교 대상. 같은 설정의 수치 비교는 GKD 논문에 없음 |
| Wu 외(arXiv:2404.02657, "Rethinking Kullback-Leibler Divergence in Knowledge Distillation for LLMs") | **LLM KD에서 역 KL이 모드 추구라는 통념과 달리 모드 추구도 평균 추구도 나타나지 않는다**고 이론·실험으로 주장, 두 KL이 같은 목적을 공유해 충분한 에폭에서 수렴. 초기 에폭에서는 역 KL은 꼬리, 순방향은 머리에 집중. AKL을 제안 | GKD의 "모드 추구 대 모드 포괄" 설명(그림 A.16)에 대한 반박 방향. `04` C2 |
| Gemma 2 (arXiv:2408.00118) | 2B와 9B를 다음 토큰 예측 대신 **지식 증류**로 학습 | 초록에는 온정책 사용 언급 없음. 본문(온정책 증류 사용 여부) 미확인 |
| Qwen3 (arXiv:2505.09388) | 초록: 플래그십 모델의 지식을 이용해 작은 모델의 계산 자원을 줄이면서 경쟁력 유지("leveraging the knowledge from the flagship models") | 초록에는 온정책 증류 명시 없음, 본문(강-약 증류 단계) 미확인 |
| Self-Distilled Reasoner(OPSD, `../self_distilled_reasoner/`) | 같은 모델이 풀이 흔적을 보는 교사·학생. 그 분석 `02`가 OPSD의 식 6이 GKD의 목적과 같다고 정리 | 교사가 같은 모델이라는 점이 다름. β 규약은 그 분석 04 D1과 `04` D1이 서로 일치 |

위 표의 후속 판단은 모두 초록에서 읽은 것이며, 본문(실험 조건, 수치)은 읽지 않았습니다.

## 4. GitHub와 자료 표

| 자료 | 내용 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|---|
| GKD 공식 코드 | **논문에 링크 없음**(본문 `github`·`code` 검색에서 T5 체크포인트 저장소 한 곳뿐). GitHub 검색에서도 저자 저장소를 찾지 못함 | — | — | — | 코드 대조는 하지 않고 제3자 구현만 확인(`04` D) |
| huggingface/trl `GKDTrainer`(`trl/experimental/gkd/`) | `generalized_jsd_loss`, `lmbda`, `beta`, `seq_kd` | Apache-2.0 | 20,097 | 2026-12-26 | 커밋 651791e. 제3자 구현이라 논문과의 일치는 "논문이 쓴 수식과의 일치"로만 읽을 것. 정적으로만 읽음(`repo/`, gitignore) |
| microsoft/LMOps `minillm` | MiniLLM 공식 코드 | MIT | 4,480 | 2026-09-15 | 읽지 않음(비교 대상 지정만) |
| wutaiqiang/LLM_KD_AKL | Wu 외 AKL 코드 | 라이선스 표기 없음 | 23 | 2024-10-22 | 읽지 않음 |
| T5 체크포인트(LM-adapted T5v1.1) | 논문 부록 A.2의 GCS 주소 | 확인 안 함 | — | — | 받지 않음 |

## 5. 이 저장소와 이웃 저장소 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `../kd_hinton/` | 소프트 라벨 증류의 원형(T-softmax, KL, T² 배율). GKD는 T=1, 토큰 단위, 학생 접두사로 옮김. 이 분석의 `minimal_impl.py`가 그 분석에 이어 역 KL과 일반화 JSD의 기울기 닫힌 식을 열거 기반으로 추가합니다 |
| `../self_distilled_reasoner/` | 온정책 자기 증류. 식 6이 GKD 목적과 같음(그 분석 02). 교사 순전파 비용 포함 여부 같은 비용 계산을 비교할 때 이 논문 부록 A.2의 오버헤드 산술(`03` §5.4)이 대응 |
| `../dmd/`, `../progressive_distillation/` | 확산 모델 증류. DMD는 역 KL 구조(생성기 표본 위에서 점수 차이)이고 한 모드에 머무는 정지점이 있음 — 이 분석 `03` §4의 토큰 모델 결과와 같은 구조("분포 일치 목적의 정지점이 모드 선택을 못 함") |
| `../minitron/` | 가지치기 + 로짓 증류(순방향 KL, τ=1). 오프폴리시 증류 사례 |
| `../deepseek_r1/` | 강한 교사의 생성물로 작은 모델 SFT(SeqKD에 해당) |
| `../dapo/`, `../dr_grpo/`, `../negative_only_po/`, `../entropy_preserving_rl/` | RLVR 계열(4축). 같은 "학생이 만든 표본 위에서 신호를 받는다"는 구조이지만 신호가 교사 분포가 아니라 검증 보상. GKD의 식 (5)가 두 신호를 α로 섞음 |
