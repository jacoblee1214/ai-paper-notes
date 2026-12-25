# 01. 논문 분석: Honeybee (arXiv:2312.06742)

*Honeybee: Locality-enhanced Projector for Multimodal LLM* (Junbum Cha*, Wooyoung Kang*, Jonghwan Mun*, Byungseok Roh; Kakao Brain). **CVPR 2024 포스터(Highlight)**, 정식 proceedings pp. 13817–13827. 분석 판은 **arXiv v2**(2024-04-01, 19쪽, "CVPR 2024 camera-ready")이고 CVF 판과 같은 제목·저자입니다. 아래 표·식 번호는 v2 기준입니다.

## 0. 판본과 학회

- **학회 확인(2026-12-25).** CVPR 공식 목록 `cvpr.thecvf.com/static/virtual/data/cvpr-2024-orals-posters.json`에서 제목, 저자 4명(Junbum Cha, Woo-Young Kang, Jonghwan Mun, Byungseok Roh), id 29641, decision **"Accept: Poster (Highlight)"**, Poster Session 3(2024-06-20), 논문 주소가 CVF Open Access `.../CVPR2024/html/Cha_Honeybee_..._CVPR_2024_paper.html`로 연결됨을 확인했습니다. CVF 페이지(pp. 13817–13827, arXiv 링크 포함)도 열었습니다. 공식 코드 README에도 "Of the 2719 accepted papers, 324 (11.9%) were selected as highlights"라는 문구가 있습니다. 목록 JSON은 확인 뒤 지웠습니다. 웹 검색은 쓰지 않았습니다.
- **v1(2023-12-11) → v2(2024-04-01) 차이**:
  - 표 3이 바뀌었습니다. v1은 4행(리샘플러 144, 선형 256, C-Abstractor 144, **D-Abstractor 144**: POS 138.3, MMB OL 45.7, SEED SR 49.3, IL 57.8, AvgN 52.9)이고 s/step 열이 없었습니다. v2는 B1–B6 라벨과 s/step 열을 넣고, **D-Abstractor 행을 빼고** 256토큰 행(리샘플러 B5, C-Abstractor B6)을 더했습니다. 따라서 v2의 공간 이해 비교에 D-Abstractor는 없습니다.
  - 5절이 "5.5 Putting It Altogether / 5.6 Additional Results"(v1)에서 "5.4 Putting It Altogether"(v2)로 합쳐졌고, 표 16(MM-Vet, MMMU, POPE)에 7B-256, 13B-256·576 행이 늘었습니다.
  - 표 1, 4, 5, 6, 7, 8, 9, 10의 수치는 v1과 v2가 같습니다(숫자 토큰 대조에서 달라진 것은 위 표 3·16 관련 값뿐).

## 1. 문제

MLLM(시각 인코더 → **projector** → LLM)에서 projector는 (i) 성능(시각 토큰 품질)과 (ii) 효율(LLM이 계산의 대부분이라 시각 토큰 수가 효율을 결정)에 모두 영향을 주는데 덜 탐구됐다는 주장입니다(§1). 저자가 정리한 두 성질은 다음입니다.

1. **유연성**: 시각 토큰 수 M을 입력 특징 수 N과 독립적으로 정할 수 있어야 함. 선형 투영은 M = N(일대일)이라 불가능하고, 리샘플러·Q-Former(학습 가능 질의 M개 + cross-attention)는 가능(§3.1).
2. **국소성 보존**: 시각 특징의 국소 맥락을 잃지 않아야 함. 리샘플러는 일부 salient 영역만 보고 나머지를 놓친다고 주장하며 그림 3(좌, 어텐션 맵 한 예)과 부록 H.1 그림 9가 근거입니다. 공간 이해 과제에서 선형이 리샘플러보다 낫다는 점은 표 3(B2 대 B4)입니다.

## 2. 방법

### 2.1 구조와 학습 (§3)
- 식 (1): p(Y | X_img, X_text) = ∏ p(w_i | X_img, X_text, w_<i). 표준 자기회귀 손실이고 새로운 것은 없습니다.
- 시각 인코더 CLIP ViT-L/14(7B는 224px, 13B는 336px), LLM은 Vicuna-v1.5 7B·13B. CLIP의 **끝에서 두 번째 층** 특징을 씁니다(§5.1, 표 10 ii). 이미지 표지 토큰은 쓰지 않음(표 10 i).
- 2단계: (1) 인코더·LLM 동결, projector만 이미지-텍스트(BlipCapFilt, COYO100M)로 사전학습, (2) projector + LLM 전체 미세조정(LoRA 아님, 표 10 iv). 짧은 일정(절제용): 사전학습 50k 스텝·지시 4k 스텝, 긴 일정(최종): 200k·10k(표 11).

### 2.2 C-Abstractor (§3.2.2, 그림 4a)
- L개 ResNet 블록 → 적응 평균 풀링(임의의 제곱수 M개 토큰으로) → L개 ResNet 블록. M이 입력 격자 수보다 커질 수도 있음("더 많은 시각 토큰으로도 투영"). 변형 비교(표 9): ResNet(SE 포함 bottleneck)이 ConvNeXt, 표준 3×3 합성곱보다 낫다고 보고합니다. 최종 설정은 총 6블록(C-Abstractor는 L = 3)입니다(부록 C).

### 2.3 D-Abstractor (§3.2.2, 식 (2), 그림 4b)
- 리샘플러의 학습 가능 질의에 deformable attention을 적용: z^{l+1} = Σ_k A_k^l · X_feat(p + Δo_k^l). 기준점 p, 샘플링 오프셋 Δo, 가중치 A는 모두 질의의 선형 투영입니다. 추가 두 기법은 (a) 학습 질의를 특징 맵의 적응 평균 풀링으로 초기화(v-pooled Q), (b) 기준점을 특징 맵 전체에 균일하게 수동 초기화(M-RP)입니다(부록 B.4, 표 9 아래 세 행).

### 2.4 "숨은 레시피" (§4, §5.3)
- 데이터 구성(표 2, 4): 작업 군별 제거로 기여를 봄. 균형 전략 5종(표 5a), 지시 vs 멀티태스크 식별자(5b), 템플릿 세분도·다양성(5c), 멀티턴과 중복 제거(5d), 추가 레시피(표 10).
- 결론(저자): per-dataset을 손으로 조정한 샘플링 비율(표 12), 데이터셋마다 하나의 세분화된 템플릿, 멀티턴 + 중복 제거.

## 3. 실험과 주요 수치

| 항목 | 위치 | 핵심 수치 |
|---|---|---|
| 비교 설정 | §5.1 | 벤치마크: MME(지각 MMEP), MMBench-dev(MMB), SEED-Bench 이미지(SEED-I), LLaVA-Bench In-the-Wild(LLaVAW, GPT-4 판정). 지표는 공식 구현, AvgN은 상한으로 정규화한 평균 |
| 공간 이해 | 표 3 | 여섯 공간 과제(MME 위치, MMB SR·OL·PR, SEED SR·IL)의 AvgN: 리샘플러 144 43.9, **C-Abstractor 144 53.5**, 선형 256 52.6, 리샘플러 256 45.6, **C-Abstractor 256 56.3** |
| 토큰 수별 | 표 8, 그림 1 | AvgN(MMB·SEED-I·MMEP): C-Abstractor 64/144/256/400 = 69.5/70.6/71.6/72.3, 리샘플러 64.8/64.2/67.2/68.1, 선형 256 70.0. s/step 1.65–4.15 |
| 구조 절제 | 표 9 | 2층 MLP 70.2, 6층 MLP 69.1, 리샘플러(+위치 임베딩) 64.2(64.4), ConvNeXt 68.1, 표준 합성곱 65.0, D-Abstractor 69.7(v-pooled Q 제거 69.2, M-RP 제거 68.7) |
| 데이터 구성 | 표 4 | D1 기준 대비 단일 데이터셋(D2), 작업 군 제거(D3–D8), 기존 VL 데이터 제거(D9, D10) |
| 레시피 | 표 5, 10 | 균형 per-dataset-tuned 70.6 대 per-task 67.4, LoRA는 큰 하락(AvgN 44.9–48.4) |
| 최종 모델 | 표 6, 7 | 7B M=144: MMB 70.1, MME 1891.3, SEED-I 64.5, LLaVAW 67.1. 13B M=256: 73.2/1944.0/68.2/75.7. 13B M=576(표 7): 73.6/1976.5/68.6/77.5 |
| SoTA 비교 | 표 1 | "Previous SoTA" 대비 MMB +5.9, SEED-I +0.5, MMEP +130, MME +129, LLaVAW +6.8. **Honeybee 값은 표 7의 13B M=576 행**(표 6의 최종 설정 아님) |
| 효율 | 부록 A, 표 8 | 리샘플러 105M 대 선형 4M 파라미터이지만 M=144 리샘플러가 M=256 선형보다 빠름(2.28 대 3.04 s/step) |

## 4. 한계(저자가 쓴 것과 쓰지 않은 것)

- 저자: 부록 F에서 SEED-Bench는 큰 이미지·많은 토큰이 유리하고 MME의 인지(cognition) 과제는 텍스트 지향이라 지각(MMEP)만 쓴다고 밝힙니다. 7B는 POPE(환각)에서 LLaVA-1.5보다 약간 낮다고 인정합니다(표 16).
- 저자가 쓰지 않은 것(03·04에서 다룸): 모든 칸이 단일 학습 실행(시드·구간 없음), 표 3의 소표본(MME 위치 30장, MMB 하위 과제 24–81문항), 최종 SoTA 비교의 학습 자료량 차이(`03` §7), "국소성이 원인"이라는 인과 통제 부재(`03` §6), 코드 기본 설정이 논문 서술과 다른 점(`04` D1–D6).
