# 01. 논문 분석: RMCB (arXiv:2601.08134)

분석 판은 **ACL Anthology 판**(EACL 2026 Volume 1: Long Papers, pp. 1669-1754, 86쪽)입니다. 아래 위치 표기(§, 표, 식)는 논문의 번호이고, 쪽수는 Anthology 판 하단 번호입니다.

## 0. 판본

| 판 | 날짜 | 쪽수 | 비고 |
|---|---|---|---|
| arXiv v1 | 2026-01-13 | 86 | 익명 제출판. 코드·데이터 링크 대신 "Full links are omitted for anonymized submission. The OpenReview submission includes the complete code and a sample of the dataset (full dataset ≈7 GB, limited by the 50 MB upload cap)"라는 각주가 있음 |
| arXiv v2 | 2026-01-21 | 86 | 카메라 레디. 초록 아래에 Code(`github.com/ledengary/RMCB`)와 Data(`huggingface.co/datasets/ledengary/RMCB`) 링크가 들어가고 각주가 사라짐. 표 머리글에 화살표(↓, ↑)가 붙음. 그 밖의 본문·수치는 같음 |
| **Anthology** | 2026-03-24~29 학회, PDF 메타데이터 2026-03-10 | 86 (pp. 1669-1754) | v2와 본문·표 수치가 단어 단위로 같고 첫 쪽에 학회 표기("Proceedings of the 19th Conference of the European Chapter of the ACL, Volume 1: Long Papers... ©2026 Association for Computational Linguistics")와 쪽 번호만 다름 |

- 세 판의 **제목은 같습니다**("How Reliable are Confidence Estimators for Large Reasoning Models? A Systematic Benchmark on High-Stakes Domains"). 이 저장소에서 v1이 다른 논문이거나 제목이 달랐던 사례(2501.15446, 2606.00232, 2602.06098)와 달리 이번에는 해당 없음입니다.
- 비교 방법: 세 PDF를 `pdftotext -raw`로 단어 단위로 나눠 diff했습니다. v1→v2는 위 링크·각주·표 머리글 차이뿐이고, v2→Anthology는 학회 표기와 쪽 번호(290개 토큰)뿐입니다. 표 수치 차이는 없습니다.
- 더 늦은 판은 Anthology(2026-03)이므로 이 판을 `paper/paper.pdf`로 두고 분석하며, arXiv v1과 v2는 `.scratch/`에 둡니다. 저장소에는 Anthology 판 하나만 커밋합니다.
- 학회: Anthology 페이지(`aclanthology.org/2026.eacl-long.78/`)에서 제목과 저자 7명, Volume 1 Long Papers, Rabat, March 2026, doi 10.18653/v1/2026.eacl-long.78을 확인했습니다(2026-12-07). arXiv 코멘트도 "Accepted to ... EACL 2026 main conference"입니다.

## 1. 문제

대형 추론 모델(LRM)은 긴 다단계 추론 뒤에 답을 내므로, 기존의 단답용 확신 추정(말한 확신, 토큰 확률, 은닉 상태 프로브)을 그대로 쓰기 어렵고 일관성 기반 방법은 긴 추론을 여러 번 뽑아야 해 비쌉니다(§2). 저자들은 (1) 고위험 도메인을 포함한 공개 벤치마크가 없고, (2) 청크 단위 방법(PHSV)과 더 복잡한 구조를 체계적으로 비교한 연구가 없으며, (3) 판별(AUROC)과 보정(ECE)의 상충이 이해되지 않았다는 세 공백을 든다(§2 끝).

## 2. 벤치마크 구성 (§3, 부록 B)

- **문항**(표 1, 표 5, 표 15): 훈련 10개 데이터셋 × 각 1,000문항(seed 23)= 10,000, 시험 6개 데이터셋 51,951문항. 훈련과 시험은 **서로 다른 데이터셋**입니다(예: GSM8K로 훈련, MATH로 시험). 시험 구성은 LegalBench 21,167(40.7%), MMLU-Pro 11,987, BBH 6,509, MedMCQA 6,150, MATH 5,000, FinQA 1,138입니다(합 51,951, 일치).
- **LRM 6개**(§3.1, 부록 A): Phi-4-mini-flash-reasoning(3.85B), Qwen3-8B, Qwen3-14B, Magistral-Small-2506(23.6B), EXAONE-Deep-32B, QwQ-32B. vLLM, **temperature 0, 최대 4,096 토큰**, 문항당 **한 번**의 생성(부록 B.5). Magistral과 Phi에는 반복 방지 페널티를 별도 적용.
- **트레이스 수**(§3.2, 표 27, 28): 61,951문항 × 6모델 = 371,706 중 약 6.5%(빈 출력, 반복 루프)를 뺀 **347,496개**. 이 중 훈련 55,472, **시험 292,024**입니다(표 27, 28의 모델별 합, `analysis/03` §1).
- **정답 라벨**(§3.2, 부록 B.7, 표 26): "객관식은 문자열 일치, 개방형은 LLM 판정자(GPT-5-nano)가 의미 동치 판정." 판정자에는 질문, 정답, 모델 답을 주고 같은지만 묻습니다. 청크마다도 같은 방식으로 라벨(1/0/null)을 붙입니다. 비용 약 $746. 판정 타당도의 근거는 Kapoor 외(2024)가 GPT-4 판정과 사람의 평균 차이 4.5%를 보고했다는 인용뿐이고 **이 벤치마크의 사람 대조·κ는 없습니다**(한계 절에서 "expert human annotation이 아닌 LLM judge"라고 인정).
- **청크 분할**(부록 B.6): Zhang 외(2025)의 키워드 규칙을 확장한 휴리스틱(표 25).
- **공개**(부록 B.9): 원 데이터셋 16개의 라이선스가 섞여 있어 완전한 벤치마크는 배포하지 않고, 트레이스·라벨의 "derived data file"(CC BY 4.0이라고 서술)과 재구성 스크립트(MIT)를 냅니다. 재구성한 전체는 비영리 연구용입니다.

## 3. 비교한 추정기 (§4.3, 부록 C)

모두 **LRM을 고정**하고 사후에 학습하는 분류기입니다(말한 확신 YVCE만 학습 없음). 표 2는 37개 변형 중 11개만 보이고 전체는 표 46입니다(§4.3 본문은 "over fifteen", 초록은 "over ten"이라고 적어 서술이 일관되지 않음).

| 계열 | 입력 | 변형 |
|---|---|---|
| YVCE | LRM이 스스로 10단계 확률 범주를 말함(Yoon 외 2025, 추가 한 턴) | 1 |
| P(IK) | 질문 마지막 토큰의 은닉 상태 → MLP | 1 |
| PHSV, PHSV-half | 청크 은닉 상태 → MLP, 마지막 청크 값을 점수로 | 2 |
| SFHS | 청크 은닉 상태 더미 → MLP/Conv/LSTM | 3 |
| TLCC | 토큰 로짓 통계 10종 × 4집계 + 길이(청크당 41차원) → MLP/Conv/LSTM | 3 |
| GNN-SB / SR / CD | 청크 그래프 → GCN, GAT, GraphSAGE / GINE, NNConv, Transformer / GCN2Conv 등 | 3+3+8 |
| CE, LateFusion | PHSV-half 특징 위의 DT, KNN, LogReg, RF, XGB, 은닉 상태와 확신 궤적의 결합 | 5+6 |
| ETTIN, ETTIN-HGA | 추론 전문 텍스트 → ETTIN 인코더(+청크 계층 게이트 어텐션) | 2 |

- 훈련(§4.4, 부록 E): 모델마다 Optuna TPE 최대 100회 시도, 목적 CompositeScore = 0.6·AUROC + 0.4·(1−ECE)(검증 20%), "Youden 최적 임계에서 민감도·특이도 ≥ 0.5"인 시도만 후보, 훈련 가능 파라미터 3.2M 이하, 배치 32, 최대 200 에폭, 인내 20.
- 지표(§4.2, 부록 D): AUROC, ECE(**등폭 10구간**, D.1), Brier, Acc, F1, Spec, AUCPR. ECE와 AUROC는 **데이터셋별로 계산**해 표 32-37(LRM×데이터셋×방법)에 두고, 표 2·46은 "데이터셋 평균 → LRM 평균"의 비가중 이중 평균과 **6개 LRM 평균의 표준편차(±)**입니다. 신뢰 구간, 시드 반복, 검정은 본문과 부록에 **없습니다**(`seed`는 문항 추출에만 나옴).

## 4. 결과 (§5, 표 2, 그림 1-2)

- 판별: ETTIN AUROC 0.672(F1 0.698), ETTIN-HGA 0.670. 은닉 상태 계열 최고는 GNN-SB-GraphSAGE 0.659, GNN-SR-Transformer 0.656. PHSV 0.598, YVCE 0.603. YVCE의 AUCPR 0.696은 표 2에서 최고(`04` C15).
- 보정: ETTIN-HGA ECE 0.148, GNN-SB-GCN 0.150, GNN-SB-GraphSAGE 0.154, ETTIN 0.160. Brier 최고 GNN-SR-Transformer 0.208. YVCE ECE 0.279.
- 그림 2(데이터셋별 신뢰도 도표): MedMCQA는 거의 모든 방법이 납작하고 어긋남, MMLU-Pro와 BBH는 대각선에 가까움.

## 5. 논의의 주장 (§6)과 결론 (§7)

1. **AUROC와 ECE의 지속적 상충**: ETTIN은 AUROC 1위지만 ECE는 아님(그림 1에서 우상단에 방법이 없음).
2. **텍스트 인코더는 판별에 강하고 보정에는 구조 인지가 필요**: ETTIN → ETTIN-HGA에서 "HGA 층 하나가 유일한 차이"이고 ECE 0.160 → 0.148(7.5% 상대 개선).
3. **구조 복잡도가 성능을 보장하지 않음**: GNN-SR-Transformer(AUROC 0.656, ECE 0.175) 대 SFHS-Conv(0.653, 0.165).
4. **로짓 신호(TLCC)는 강하지만 판별에는 부족**: 보정은 경쟁적, AUROC는 ETTIN에 못 미침.
5. **2단계 특징 추출은 가능하나 일관되지 않음**: GNN-CD, LateFusion, CE.
6. **단순 기준선과 직접 확신 프로빙은 믿을 수 없음**: YVCE가 "가장 보정이 나쁜 모델", PHSV도 약함.
7. 결론: 은닉 상태 표현 기반 방법은 구조와 무관하게 "성능 천장"에 부딪히고, 앞으로는 정적 은닉 상태 밖의 신호원이 필요합니다.

## 6. 한계 (저자 서술, 부록 포함)

- 청크 수준 표현만 다룸(전체 토큰 로짓 분포는 저장 비용 때문에 제외), 청크 분할은 키워드 휴리스틱, **라벨은 LLM 판정자이고 전문가 주석이 아님**, **일관성 기반 방법은 추론 비용 때문에 제외**, 영어와 특정 LRM에 한정(Limitations).
- 윤리 절: 자동 확신 점수로 고위험 출력을 사람 감독 없이 승인하면 해롭고, 확신 모델이 편향을 증폭할 수 있다.

## 7. 주장 목록과 근거 위치 (04에서 검증)

| ID | 주장 | 위치 |
|---|---|---|
| A1 | RMCB는 347,496개 트레이스(6 LRM)로 구성된 첫 대규모 공개 자원 | 초록, §1, §3.2 |
| A2 | ETTIN이 AUROC 0.672로 최고 | 초록, §5, 표 2 |
| A3 | ETTIN-HGA가 ECE 0.148로 최고 | 초록, §5, 표 2 |
| A4 | AUROC와 ECE 사이에 지속적 상충이 있음 | 초록, §6, 그림 1 |
| A5 | HGA 층이 ECE를 7.5% 개선 | §6 |
| A6 | 구조 복잡도는 성능을 보장하지 않음(GNN-SR vs SFHS-Conv) | §6 |
| A7 | TLCC: 로짓 통계는 보정은 경쟁적이나 AUROC는 ETTIN보다 낮음 | §6 |
| A8 | YVCE는 가장 보정이 나쁜 모델, PHSV는 두 축 모두 약함 | §5, §6, 표 2 |
| A9 | 은닉 상태 방법은 아키텍처와 무관하게 성능 천장에 있음 | 초록, §6, §7 |
| A10 | MedMCQA는 "exceptionally challenging"이고 데이터셋 특성이 보정에 영향 | §5, §6 |
| A11 | 정답 라벨이 문서화된 방식으로 신뢰할 만함(LLM 판정자는 문헌으로 검증됨) | §3.2, 부록 B.7 |
| A12 | 훈련·시험이 분리되어 있어 추정기가 도메인 간에 일반화된다고 읽을 수 있음 | 표 1, §4 |
