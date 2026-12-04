# 02. 계보와 관련 자료

## 1. 계보 (이 논문이 무엇을 물려받고 무엇을 바꿨나)

| 구성 요소 | 출처 | V2에서 | 위치 |
|---|---|---|---|
| 아핀 불변(척도·이동 불변) 시차 손실, 다중 데이터셋 혼합 학습 | MiDaS (arXiv:1907.01341, 식 4–7) | 그대로 사용. 정렬은 중앙값/평균 절대 편차 | §5.2, V1 식 1–3 |
| 기울기 정합 손실 L_gm | MiDaS 식 11 (K=4) | 가중치 1:2, 합성 데이터에서만 선명도에 도움이 된다고 B.7에서 주장 | §5.2, B.7 |
| 의사 라벨로 학생을 키우는 자기 학습 | Depth Anything V1 (arXiv:2401.10891, CVPR 2024), V1은 라벨 150만 장 + 의사 라벨 6,200만 장 | 라벨 실사진을 전부 합성 59.5만 장으로 교체, 학생은 의사 라벨만 사용, 교사를 ViT-G로 키움 | §1, §5 |
| DINOv2 인코더 + DPT 디코더 | DINOv2, DPT | 그대로. 코드 확인: V1은 마지막 4개 층 특징을 우연히 썼고 V2는 중간 층(L은 4, 11, 17, 23번)을 씀 | README(`04` D6) |
| 특징 정렬 손실(DINOv2 고정 특징과 코사인) | V1 식 9, 허용 여백 α=0.85 | "V1을 따른다"는 한 문장만 | §5.2 |
| 상위 손실 영역 무시 | MiDaS 절삭 손실(상위 20%, 식 7)과 유사 | n=10%로 의사 라벨에 적용. V1에는 없는데 "V1과 같다"고 씀(`01` §2) | §5.2 |
| 합성 깊이 데이터 | Hypersim, TartanAir, IRS, BlendedMVS, VKITTI2 | 5개 세트 | 표 7 |
| 라벨 수준 증류 | Hinton 증류(`../kd_hinton/`)와 Noisy Student류 자기 학습 | 특징·로짓이 아니라 의사 라벨 | §4, §8 |
| 쌍 서수 평가 | DIW (Chen 외, 2016) | DA-2K: 같은 주석 형식(희소 점 쌍)을 새 장면 구성으로 | §6.2, C.2 |

**가까운 대안.**
- **확산 기반 깊이:** Marigold, GeoWizard, DepthFM(Stable Diffusion을 깊이 잡음 제거기로 사용). 논문의 비교는 DA-2K 정확도, V100 지연(그림 1), 파라미터 수입니다(`03` §5).
- **메트릭 깊이 기반 모델:** Metric3D V1, V2, ZeroDepth. V2는 라벨 장수 경쟁을 비판하고 합성 + 의사 라벨 경로를 택합니다(§2).
- **동시기 후속:** Video Depth Anything(영상 일관성, 2025-01-22, 공식 README 소식), Prompt Depth Anything(저해상도 LiDAR 프롬프트로 4K 메트릭 깊이, 2024-12-22, README 소식), Depth Anything 3(arXiv:2511.10647, ICLR 2026 구두, 이 저장소 253번), VGGT(arXiv:2503.11651, 이 저장소 107번).

## 2. 이후 문헌이 확인·수정한 것 (확인한 만큼만)

- **인코더의 register 변형이 깊이에서 더 나쁘다(표 13).** DINOv2-L+reg는 L과 비슷하지만 G+reg는 Sintel AbsRel .753 대 .530으로 크게 나쁩니다. 논문은 Probe3D [3]와 같다고만 쓰고 이유를 분석하지 않습니다. register 논문(`../vit_registers/`)의 표 2는 NYUd 깊이가 register로 −3.2% 좋아진다고 보고해 방향이 다르며(다른 평가: 선형 탐침 대 DPT 전체 학습) 이 차이를 두 논문 모두 설명하지 않습니다.
- **README 정정:** V1의 "마지막 4개 층" 사용은 의도치 않은 것이었다는 공식 설명(V1 저장소 이슈 #81을 인용)이 README에 있고, "정확도와 세부는 개선되지 않았다"고 적습니다.
- 공식 저장소는 2026-03-24까지 갱신됐고(커밋 `a561b849`) V1 대비 알려진 정정은 위가 전부입니다. 학회 이후 독립 재현 논문은 이번 분석의 검색 한도 밖이라 찾지 않았습니다.

## 3. 이 저장소·이웃 저장소의 관련 분석

| 분석 | 관계 |
|---|---|
| `../dinov2/` | V2의 인코더. 사전학습 142M 이미지의 DINOv2가 합성→실사진 전이를 가능케 하는 유일한 인코더라는 것이 표 13(그림 5)의 주장. DINOv2 일반화 성질의 근거는 그쪽 분석 |
| `../vit_registers/` | DINOv2-G+reg가 깊이에서 크게 나쁘다는 표 13. 고노름 토큰이 밀집 예측에서 하는 역할의 반례 후보 |
| `../kd_hinton/` | 증류와의 구분(라벨 수준, 큰 크기 차이에서 특징 증류가 위험하다는 논리) |
| `../mae/`, `../simclr/` | 사전학습 인코더 비교(표 13의 BEiT, SAM, SynCLR)에 쓰인 계열의 배경 |
| `../sam2/` | SA-1B(의사 라벨 소스 중 17.8%)와 SAM 키 포인트(DA-2K 쌍 선정)를 공유 |

## 4. GitHub와 자료

| 자료 | 주소 | 라이선스 | 별 / 마지막 push | 비고 |
|---|---|---|---|---|
| Depth-Anything-V2 (코드) | github.com/DepthAnything/Depth-Anything-V2 | Apache-2.0 | 9,267 / 2026-03-24 | 커밋 `a561b849`. 상대 깊이 학습 코드 없음 |
| 가중치 Small | HF depth-anything/Depth-Anything-V2-Small | Apache-2.0 | | HF 카드와 README 일치 |
| 가중치 Base, Large | 같은 조직 | **CC-BY-NC-4.0** | | 비상업 |
| 가중치 Giant | | | | README "Coming soon", HF 저장소 확인 안 됨(2026-12-04) |
| 메트릭 모델(Hypersim, VKITTI) S/B/L | HF `Depth-Anything-V2-Metric-*` | HF 카드 **Apache-2.0** (L 포함) | | 기본 L 가중치가 CC-BY-NC인데 메트릭 L 카드는 Apache-2.0: 불일치(`04` D7) |
| DA-2K | HF datasets/depth-anything/DA-2K | Apache-2.0 | | DA-2K.zip 681 MB. `annotations.json`만 HTTP Range로 0.2 MB 받아 사용 |
| V1 코드 | github.com/LiheYoung/Depth-Anything | Apache-2.0 | 8,263 / 2024-07-17 | |
| Video Depth Anything | github.com/DepthAnything/Video-Depth-Anything | Apache-2.0 | 2,376 / 2025-10-07 | |
| Prompt Depth Anything | github.com/DepthAnything/PromptDA | Apache-2.0 | 1,191 / 2026-01-29 | |
| Marigold | github.com/prs-eth/Marigold | Apache-2.0 | 3,268 / 2026-09-06 | 비교 대상 |
| Depth Anything 3 | github.com/ByteDance-Seed/Depth-Anything-3 | Apache-2.0 | 6,778 / 2026-07-27 | 253번 |
