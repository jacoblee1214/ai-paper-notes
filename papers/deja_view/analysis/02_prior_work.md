# 02. 계보, 가까운 대안, 이 저장소의 다른 분석과의 관계

## 1. 계보

| 줄기 | 논문 | 이 논문이 가져온 것 |
|---|---|---|
| 다시점 피드포워드 재구성 | DUSt3R(Wang 외 2024), MASt3R(Leroy 외 2024), VGGT(Wang 외 2025), Pi3(Wang 외 2025b), MapAnything(Keetha 외 2026), Depth Anything 3(Lin 외 2025) | 입력·출력 표현(깊이 + 광선 지도는 DA3), 프레임·전역 어텐션 교대(VGGT), 첫 시점 기준 좌표, DUSt3R식 독립 정규화 손실 |
| 반복 정련 | RAFT(Teed·Deng 2020), 스테레오·SLAM·MVS로의 확장, iLRM(Kang 외 2026) | 가벼운 갱신기가 고정 특징 위에서 반복한다는 관념. 이 논문은 갱신기를 전체 트랜스포머 블록으로 키우고 중간 손실을 없앰 |
| 가중치 공유 깊이 | Universal Transformer(Dehghani 외 2019, 적응 정지), ALBERT(Lan 외 2020), DEQ(Bai 외 2019), 순환 깊이 LM(Geiping 외 2025), 외삽하는 순환망(Schwarzschild 외 2021, Bansal 외 2022) | 층 공유와 K 엘라스틱. DEQ와 달리 고정점을 요구하지 않음 |
| 직접 동기 | RAPTOR(Jacobs 외 2026, 학습된 ViT는 소수의 반복 블록으로 근사), Starý 외 2025(DUSt3R 층별 탐침), Bratulić 외 2026(대응 탐침) | 게이트 블록 설계(RAPTOR), 대응 적중률 측정 규약(Starý, Bratulić) |
| 학습 자료 혼합 | 다국어 NMT의 온도 표본추출(Arivazhagan 외 2019) | 29개 자료에 p_i ∝ √N_i(부록 A.1) |

- **구성 요소별 출처.** DINOv2 + register(Oquab 외 2024, Darcet 외 2024), 2D RoPE(Heo 외 2024), LayerScale(Touvron 외 2021), 합성곱 깊이 머리(공식 코드 주석은 Pi3X·MoGe를 출처로 적음), 깊이 신뢰도 손실(DUSt3R).
- **이 논문이 새로 한 것.** (a) 상태 z_k를 반복 블록으로 정련하고 마지막에만 디코딩하는 설계, (b) 구간 (t_k, t_{k+1})에 조건부인 블록으로 하나의 가중치가 여러 K를 내게 하는 설계, (c) 같은 학습 조건에서 공유가 독립보다 낫다는 절제.

## 2. 가까운 대안

| 대안 | 관계 | 차이 |
|---|---|---|
| VGGT | 같은 교대 어텐션 + DINOv2 시작, 가장 직접적 비교 | 48블록(폭 1024) 독립 가중치 대 1쌍(폭 768) 16회 반복. VGGT는 카메라 헤드가 4블록 폭 2048(약 2.16억)이고 이쪽은 광선에서 자세를 복원하는 기본 경로를 쓰며 카메라 MLP는 30만 |
| Depth Anything 3 | 깊이 + 광선 표현의 출처이고 DA3-L(356M)이 FLOPs가 가장 비슷한 기준선 | 같은 FLOPs에서 매개변수 3배 |
| Pi3 | 기준 시점 없는 순열 등변 설계 | 첫 시점 기준이 없다는 점이 다름. 동적 장면 지표에서 이 논문보다 강함(표 18, 19). 277번(`pi3_geometry/`)과 표 3의 Pi3 행을 대조했습니다(`03` §3.3). |
| 순환 깊이 LM(Geiping 외 2025) | 층 반복으로 추론 계산을 늘림 | 이쪽은 3D 회귀이고 K 상한이 16으로 작음 |
| iLRM | 비공유 층을 최적화 단계로 봄 | 이 논문은 공유와 비공유를 직접 비교해 공유가 낫다고 보고 |

## 3. 이 저장소의 다른 분석과의 관계

- **`vggt/` (107번).** 이 폴더의 FLOPs·매개변수 산술은 `vggt/analysis/03_analysis.md` §1–2의 구조 수와 같은 방법입니다. 본 분석에서 VGGT의 1.2565B를 같은 식으로 다시 사용했고(`03` §1.3), VGGT 백본이 24장 518×518에서 175.6 TFLOPs라는 값이 표 3의 190.0 TFLOPs와 맞는지 대조했습니다(`03` §2.2).
- **`iso_depth_looped/` (342번, 반복 LM의 스케일링 법칙).** 질문이 같고 결론이 반대 방향입니다. 거기서는 같은 깊이에서 반복이 고유 블록의 약 0.46개만 되찾습니다(φ = 0.46 < 1). 여기서는 공유 블록이 같은 계산의 독립 블록보다 높게 나옵니다(표 4). 두 결과는 같은 양을 재지 않습니다. 설정 차이(`03` §6)를 적었습니다.
- **`dust3r/`.** 이 논문의 동기 (b)인 "DUSt3R 층별 정련"의 출발점이고 정규화 손실과 신뢰도 손실의 출처입니다.
- **`depth_anything_3/`.** DA3-L, DA3-G가 표 1–3의 기준선이고 광선 지도 표현의 출처입니다.
- **`ovggt/`, `relation_vggt/`.** 둘 다 VGGT 백본 위의 후속(스트리밍 KV 캐시, 공간 관계 분할)입니다. 이 논문의 117M 백본이 그런 파이프라인에서 VGGT를 대체할 수 있는지는 검증되지 않았습니다.
- **`vit_registers/`, `dinov2/`.** 이 모델의 시작점(register 4개, DINOv2 ViT-B)입니다. 모델은 `facebook/dinov2-base`를 기반으로 미세조정합니다(HF 모델 태그).
- **[`pi3_geometry/`](../../pi3_geometry/) (277번).** 표 3의 Pi3 행(959M, 153.8 TFLOPs)을 그 폴더의 닫힌 식과 대조했고, 매개변수는 958,696,732로 일치하며 FLOPs 153.8은 24장 518×518에서만 맞습니다(`03` §3.3). 그 폴더의 02 §4에서도 이 폴더를 가리킵니다.

## 4. 자료 표 (2026-12-28 확인)

| 자료 | 주소 | 라이선스 | 상태 |
|---|---|---|---|
| 논문 | arxiv.org/abs/2605.30215 (v3) | CC BY 4.0 | NeurIPS 2026 구두 |
| 공식 코드 | github.com/nv-tlabs/dvlt (커밋 `d9f1c0c`, `repo/`) | Apache-2.0가 주(일부 VGGT License, 제3자 고지는 `THIRD_PARTY_LICENSES.md`). GitHub API는 `NOASSERTION` | 별 605, fork 36, 열린 이슈 7, 마지막 push 2026-11-13 |
| 가중치 | huggingface.co/nvidia/dvlt (`model.safetensors` 468,367,852 바이트) | HF 메타데이터 `nvidia-oneway-noncommercial`(비상업), `LICENSE.txt` | 마지막 수정 2026-11-13, 내려받기 784, 좋아요 68. 받지 않음 |
| 프로젝트 | research.nvidia.com/labs/dvl/projects/dvlt | | |
| OpenReview | openreview.net/forum?id=Eidz3t6qmk | | NeurIPS 2026 |

- **출시 상태(README).** 추론 코드, 가중치, 평가 코드(5개 벤치마크의 전처리·로더), 학습 코드가 공개되어 있습니다. 학습 자료 로더는 ScanNet++ 하나만 공개이고 나머지 28종 로더는 미공개입니다(README 출시 목록에 체크 없음). 따라서 29종 혼합 학습은 코드만으로 재현되지 않습니다.
- **평가 비교 기준선 래퍼.** 코드는 VGGT, VGGT-Ω, DA3, MapAnything, Pi3의 평가 래퍼를 포함하고 각 패키지는 따로 설치해야 합니다(README).
