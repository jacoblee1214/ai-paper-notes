# 02. 계보와 이웃

## 1. 계보

| 층 | 선행 | 이 논문이 가져온 것 |
|---|---|---|
| 사전 학습 | SAE (Bricken 외 2023; Cunningham·Huben 외 ICLR 2024; Gao 외 2025), JumpReLU(Rajamanoharan 외 2024) | 활성 함수와 희소 손실(식 4, 6, 7) |
| 대체 모델 | 트랜스코더(Dunefsky 외 NeurIPS 2024), 교차층 트랜스코더·귀속 그래프(Ameisen 외 2025) | 구조 전체. 이 논문의 새 부분은 ViT로 옮긴 것과 식 (2)–(3)의 전역 읽기 |
| 회로 | ACDC(Conmy 외), 귀속 패칭(Nanda), ATP*(Kramár 외), 희소 특징 회로(Marks 외) | 충실도·완전성 정의, 평균 절제 |
| 비전 SAE | Pach 외 NeurIPS 2025(비전-언어 SAE, monosemanticity 지표), SpLiCE(Bhalla 외 2024) | 지표와 Waterbirds 비교 대상 |
| 거짓 상관 | Neuhaus 외 ICCV 2023, Singla·Feizi 2022, Sagawa 외 2019(Waterbirds) | 발견 사례의 정답 근거 |

## 2. 가까운 대안

- **데이터셋 규모 귀속 평균**: 저자도 인정하듯 전역 그림을 얻는 기존 방법입니다. 이 논문은 "비싸다"고 주장하지만 같은 클래스 선택 과제에서 귀속 기반 선택과 직접 비교하지 않습니다(`03` §1).
- **SAE + 간선 귀속**(Marks 외): 그림 5가 비교 대상이지만 SAE 쪽 재구성 대상(잔차 대 MLP 출력)과 설명 분산이 적혀 있지 않습니다.
- **개념 병목·CLIP 사전**(SpLiCE 등): 표 2에서 비교. 사람이 고른 개념 목록 대 집단 라벨을 쓰는 자동 선택으로 전제가 다릅니다(`03` §2).

## 3. 구성 요소별 출처와 새로운 것

- 새로운 것: (a) CLT를 ViT에 적용(CLS 토큰 포함, 위치 합산), (b) 식 (2)의 가중치 읽기와 식 (3)의 재가중, (c) 세 응용.
- 아닌 것: CLT, JumpReLU, 귀속 패칭, 충실도·완전성 지표, 평균 절제.
- 같은 저자의 선행 가능 연구: Li·Chen·Ma·Peng, ICML 2026 "Inside the visual mind: Neuroscience-motivated concept circuits for interpreting and steering vision transformers"(논문 참고문헌 28). 읽지 못했으므로 신규성 비교는 보류합니다.
- 같은 연구실: Ma 외 ECCV 2026(의료 AI의 "오류 감각", 참고문헌 30)도 내부 개념으로 검증하는 연구입니다(읽지 않음).

## 4. 이 저장소와의 관계

| 폴더 | 관계 |
|---|---|
| `sparse_autoencoders/` | SAE의 기준점과 반례. 그 인용 카드의 단서("무작위 초기화 SAE도 학습 모델 SAE와 구별되지 않는 자동 해석 지표"(Heap 외), 시드마다 다른 특징, 재구성 손실)가 이 논문의 CLT에도 그대로 물어볼 질문입니다 |
| `dead_salmons/` | 무작위 초기화 널의 관점. 이 논문에는 무작위 초기화 ViT 대조가 없습니다(`03` §5) |
| `vit_registers/` | ViT 고노름 토큰. CLT가 학습하는 CLS·artifact 토큰의 활성 통계가 레지스터 유무에 따라 달라질 수 있는 교란 요인입니다(가설) |
| `toy_superposition/` | CLT가 풀려는 중첩 문제의 토이 설정. 식 (2) 간섭 설명의 근거 |
| `clip/`, `dinov2/`, `vit/` | 논문이 CLT를 학습한 대상 모델의 원 논문 |


## 5. 자료 표

| 항목 | 값 | 확인 |
|---|---|---|
| 공식 코드 | github.com/deep-real/VisionCLT | `gh api`, 2026-12-21 |
| 라이선스 | 저장소 루트에 LICENSE 없음(GitHub license 필드 null). 포함된 SAELens는 MIT(© 2023 Joseph Bloom), circuit-tracer는 MIT(© 2024 Michael Hanna and Mateusz Piotrowski) | 파일 확인 |
| 별·마지막 push | 5개, 2026-09-11 | `gh api` |
| 커밋 | 단일 커밋 `b0806cd` ("init"), 크기 약 8.8 MB | clone |
| 체크포인트 | 없음(노트북 경로가 `/path/to/clt/checkpoint` 자리표시자) | 04 D5 |
| 영상 | 저장소 README에 YouTube 링크(열어 보지 않음) | README |
