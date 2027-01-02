# 02. 계보와 이웃 연구 (DETR, arXiv:2005.12872)

## 1. 구성 요소별 출처 (논문 §2, §3, 참고문헌)

| 구성 요소 | 출처 | 논문이 한 일 |
|---|---|---|
| 이분 매칭 손실로 집합을 예측 | Stewart 외 2015(군중 속 사람 검출, [43]), Erhan 2014, SSD, YOLO의 초기 사례([9, 25, 35]), RNN 기반 인스턴스 분할([36, 41, 42]) | 자기회귀 RNN 대신 Transformer 병렬 디코딩과 결합하고 COCO에서 현대 기준선과 비교(§2.3 "Recurrent detectors") |
| 헝가리안 알고리즘 | Kuhn 1955([20]) | 순열 불변 손실을 위해 사용(§2.1) |
| Transformer 인코더-디코더 | Vaswani 2017([47]), 위치 인코딩은 Parmar 2018·Bello 2019([3, 31]) | 비자기회귀(병렬) 디코딩. 위치 인코딩을 모든 어텐션의 q, k에 더함(식 7, 따로 [7]을 따름) |
| 병렬 디코딩 | Parallel WaveNet, Mask-Predict, 비자기회귀 번역, Imputer([29, 10, 12, 6]) | 객체 N개를 한 번에 출력(§2.2) |
| GIoU 손실 | Rezatofighi 2019([38]) | 박스를 직접 예측할 때의 크기 불균형 해소(§3.1) |
| 보조 디코딩 손실 | Al-Rfou 2019(문자 수준 언어 모델, [1]) | 모든 디코더 층에 FFN과 손실(§3.2) |
| 학습률·가중치 감쇠 | AdamW(Loshchilov, [26]) | 백본 1e-5, Transformer 1e-4 |
| 파놉틱 헤드 | Panoptic FPN(Kirillov 2019, [18]), DICE([28]), focal loss([23]) | 질의 임베딩으로 어텐션 지도를 만들어 FPN 비슷하게 확대(§4.4) |

한 줄 계보: 이분 매칭 집합 예측(2015, 소규모) → **DETR(2020-05)** → 수렴·작은 물체 수정 가지(Deformable DETR, SMCA, Conditional DETR, DAB-DETR, DN-DETR, DINO) → 속도 가지(RT-DETR) → 배정 방식 재검토 가지(DETA, H-DETR, Co-DETR) → 마스크 분류로의 확장(MaskFormer, Mask2Former).

## 2. 가까운 대안 (논문 시점)

- **앵커·제안 기반:** Faster R-CNN, Cascade R-CNN, FPN, RetinaNet(focal loss), 앵커 없는 FCOS, CenterNet(Objects as points). 이 중 Faster R-CNN(FPN)이 논문의 기준선입니다(표 1).
- **학습형 NMS·관계 모델:** Hosang 2017(Learning NMS), Relation Networks(Hu 2018)는 어텐션으로 예측 사이의 관계를 다루지만 제안 박스 좌표 같은 손으로 짠 맥락 특징을 쓴다고 논문이 구분합니다(§2.3).
- 논문이 부록 A.3에서 Detectron2의 flop 계수기를 쓰고 bmm 항을 확장했다고 적었습니다. 이 때문에 표 1의 "GFLOPS"는 곱셈-덧셈 한 쌍을 1로 세는 값이어야 ResNet-50 4.1G와 맞습니다(`03` §3, 우리 산술로 확인).

## 3. 이후 계보 (04에서 확인한 범위)

| 후속 | 바뀐 것 | 확인 수준 |
|---|---|---|
| Deformable DETR (arXiv:2010.04159, ICLR 2021 구두) | 키 표본 몇 개만 보는 변형 어텐션과 다중 스케일 | 초록(arXiv API) |
| SMCA (arXiv:2101.07448) | 회귀 인식 공동 어텐션으로 수렴 가속(DETR는 500 에폭이 필요하다고 적음) | 초록 |
| TSP-FCOS/RCNN (arXiv:2011.10881, ICCV 2021) | 느린 수렴의 원인을 헝가리안 손실과 교차 어텐션으로 진단 | 초록 |
| Conditional DETR (arXiv:2108.06152, ICCV 2021) | 조건부 교차 어텐션, 콘텐츠 임베딩 의존 완화 | 초록 |
| DAB-DETR (arXiv:2201.12329, ICLR 2022) | 상자 좌표를 질의로 직접 사용, 층마다 갱신 | 초록 |
| DN-DETR (arXiv:2203.01305) | 이분 매칭의 불안정이 느린 수렴의 원인이라고 보고 잡음 낀 정답 상자를 디코더에 넣어 복원 학습 | 초록 |
| DINO (arXiv:2203.03605) | 대조 잡음 제거, 혼합 질의 선택, look forward twice. R50 12 에폭 49.4 AP(초록) | 초록 |
| RT-DETR (arXiv:2304.08069) | 실시간 DETR, NMS가 YOLO 속도에 미치는 영향을 지적 | 초록 |
| DETA "NMS Strikes Back" (arXiv:2212.06137), H-DETR (arXiv:2207.13080, CVPR 2023), Co-DETR (arXiv:2211.12860, ICCV 2023) | 일대일 매칭의 한계를 보고 일대다 배정을 보조로 추가하거나 되살림 | 초록 |
| UP-DETR (arXiv:2011.09094) | 임의 패치 검출 사전학습 | 초록 |

(상세한 주장 대조는 `04`.) 이 폴더의 다른 분석과의 관계:

- `mask2former/`: DETR의 집합 예측과 헝가리안 매칭을 마스크 분류로 옮긴 계보의 다음 단계입니다. 그쪽 `test_minimal_impl.py`도 질의·정답 순열 불변성과 전수 열거 대조를 하므로 같은 성질이 두 폴더에서 독립 구현으로 확인됩니다. 분류 비용이 −확률이라는 점은 같고, 박스 L1·GIoU 대신 점 공유 BCE·dice를 쓰는 점이 다릅니다.
- `grounding_dino/`: DETR 계열(검출기 DINO) 위에 언어를 얹은 것입니다. 이 폴더가 확인한 "질의 100개 한계"(부록 A.5), 보조 손실, 일대일 매칭이 그쪽에서도 전제입니다. 그쪽은 900 질의를 쓰고 분류에 초점 손실(focal)을 씁니다(`grounding_dino/`의 `01`).
- `segment_anything/`: SAM 마스크 디코더는 DETR Transformer 디코더와 MaskFormer의 질의 기반 마스크 예측에서 영향을 받았다고 그쪽 `02`에 적혀 있고, 헝가리안 매칭 대신 출력 토큰 3개 중 최소 손실만 역전파합니다.
- `raft/`: 직접 관계는 없고 같은 ECCV 2020 논문입니다. 최우수 논문상은 RAFT이고 DETR는 공식 수상 목록에 없습니다(`README`의 학회 표기).

## 4. 자료 표 (2026-12-28 확인)

| 항목 | 값 |
|---|---|
| 공식 코드 | `facebookresearch/detr`, Apache-2.0, 별 15,348, 마지막 push 2024-03-12(`gh api`), 정적으로만 읽음. HEAD `29901c51d7fe8712168b8d0d64351170bc0f83e0` |
| arXiv | 2005.12872v3, 라이선스 CC0 1.0(abs 페이지의 license 링크) |
| 논문집 | Springer LNCS 12346, 쪽 213–229, DOI 10.1007/978-3-030-58452-8_13(Crossref) |
| 사전학습 가중치 | 공식 저장소가 배포(받지 않음) |
| COCO val2017 주석 | `instances_val2017.json`(20 MB), 주석 CC BY 4.0, 영상 크기만 읽음(2027-01-02, R2). 원자료는 게시본에 넣지 않고 파생 통계만 넣음 |
