# 02. 계보, 가까운 대안, 이 저장소와의 관계

작성일 2026-12-10. 계보 논문의 번호와 날짜는 arXiv API(`export.arxiv.org`, 제목 검색)로 확인했고 웹 검색은 0회입니다. 본문을 읽은 것은 RelationVGGT 하나뿐이고 나머지는 메타데이터와 RelationVGGT가 서술한 내용에 근거합니다. GitHub·Hugging Face 정보는 `gh api`와 HF API(2026-12-10)입니다.

## 1. 계보 (이전)

| 구성 요소 | 출처 | 이 논문과의 관계 |
|---|---|---|
| 피드포워드 기하 | DUSt3R(arXiv:2312.14132), VGGT(arXiv:2503.11651), **π³**(arXiv:2507.13347) | 자세 없는 다시점에서 점 지도를 직접 회귀하는 계열. 이 논문은 π³ 저장소의 **Pi3X 변형**(다중 모달 입력 모듈은 제거)을 동결 줄기로 씀. 공식 코드를 보면 "Pi3 인코더 토큰"은 DINOv2-L + 36개 디코더 블록을 모두 거친 마지막 은닉 상태이며(`04` D1) 논문의 "encoder"라는 표현보다 훨씬 무거움 |
| 다시점 일관 분할 틀 | **PanSt3R**(arXiv:2506.21348, Naver Labs Europe) | 입력 믹서(DINOv2 특징 + 기하 토큰 → 선형 사영 + RoPE 블록), 학습 틀, 코드 전체를 가져옴. 공개 저장소는 "PanSt3R의 비상업 라이선스 아래 재배포"하고 패키지 이름도 `panst3r`. 논문은 3.2절에서 "Following [7]"이라고만 씀 |
| 관계 특징 | **RelationField**(arXiv:2412.13652, Koch 외, CVPR 2025) | 가장 가까운 선행 연구. 방사장 위의 g_θ(x, z) → r (식 1). 평가 벤치마크의 ScanNet++ 26개 샘플도 여기서 가져옴. 텍스트 임베딩은 Jina v3를 그대로 씀. RelationField의 대상 물체 검색 단계(대상 범주 이름 필요)가 기준선에 남아 있어 기준선이 정답 범주를 받음 |
| 개방형 3D 분할 | LangSplat(arXiv:2312.16084), OpenGaussian(arXiv:2406.02058), Uni3R(arXiv:2508.03643) | 범주 이름 질의의 3D 분할. LangSplat·OpenGaussian은 장면별 최적화 + CLIP 특징이라 관계 질의에 구조적으로 불리함(기준선 선택 자체의 한계, `03` §4) |
| 3D 지시 분할 | ReferSplat(arXiv:2508.08252), MVGGT(arXiv:2601.06874), LangRef3DGS | 텍스트 지시문이 대상을 지목. 부록 C.1에서 비교(표 10), 두 방법 모두 시각 주체 마스크를 받지 못해 입력 인터페이스가 같지 않음 |
| 비디오·이미지 지시 분할 | LISA, Video-LISA, SA2VA(arXiv:2501.04001), UniPixel(arXiv:2509.18094) | 표 2의 기준선. 영상(시간 연속)으로 다시점을 처리 |
| 관계 주석 | Set-of-Mark 프롬프팅, Qwen3-VL(arXiv:2511.21631), 장면 그래프 생성(Xu 2017, Zellers 2018, Wald 2020) | 3.5절 파이프라인. 노드는 ScanNet++ 인스턴스를 그대로 쓰므로 노드 인식이 아니라 **엣지 라벨링**만 자동화 |
| 마스크 분할 구조 | Mask2Former(공개 코드의 `mask_transformer.py`가 파생), DPT(arXiv:2103.13413), RoPE | 디코더 블록과 화소 정렬 복호 |
| 손실 | 시그모이드 focal(RetinaNet), Dice | 3.3절. 다중 질의 변형이 새 부분 |
| 주체 마스크 도구 | SAM2, GroundingDINO, Qwen3-VL (표 4) | 시각 주체를 자동 생성하는 경로의 강건성 시험 |
| 새 평가 장면 | ScanNet++, LERF, Replica | 벤치마크 119 질의의 출처. 이미지 재배포 금지라 주석만 공개 |

## 2. 가까운 대안 (논문 본문에서)

| 대안 | 논문의 비교 | 우리 메모 |
|---|---|---|
| RelationField | 표 1, 9, 11. 최강 기준선 | 정답 대상 범주를 받고, 장면별 최적화(>3 h)와 자세가 필요. 입력이 다르므로 "정답 대상 범주를 받는 상대보다 평균에서 앞섬"이 정확한 서술(LERF에서는 짐). 평가는 저자가 재실행한 것으로 보이나 설정은 논문에 없음 |
| LangSplat, OpenGaussian | 표 1 | CLIP 특징에 전체 관계 질의를 텍스트로. 관계 구조를 모르는 기준선 |
| Video-LISA, SA2VA, UniPixel | 표 2 | UniPixel은 작은 기준선에서 mIoU 0.423 대 0.417로 앞섬. 우리의 z 계산에서 UniPixel 대비 mIoU 우위는 통계적으로 약함(`03` §4) |
| MVGGT, ReferSplat | 표 10 | 입력이 같지 않다고 논문 스스로 명시("not a matched-input ablation") |
| 공개 장면 그래프 방식(SGG) | 서술만 | 노드 분할과 고정 어휘 전제. 이 논문이 "보완적"이라고 말함 |

## 3. 후속 문헌

arXiv 메타데이터 수준에서 이 논문을 인용한 후속 논문은 확인하지 않았습니다(출간 2개월, 검색 예산 보존). 같은 줄기의 동시대 논문으로 `reading_list.md`의 8축에 `vggt/`, `dust3r/`, `depth_anything_3/`가 있고, 386번(VODA, 렌더 마스크 지표의 맹점)·388번(에이전트 기하 인식)은 같은 묶음에서 다룹니다.

## 4. 같은 저장소 내 관련 분석

| 폴더 | 관계 |
|---|---|
| `vggt/` | VGGT가 이 논문의 모체. VGGT의 "교대 프레임·전역 어텐션"을 이 논문은 절제 표 3에서 "alternating-attention [4]" 변형으로 비교(0.394 대 0.445). 단 이 변형의 구현이 VGGT 원형과 같은지는 코드로만 알 수 있음(`04` D8) |
| `dust3r/` | 점 지도 회귀 계열의 시작. RelationVGGT는 점 지도를 직접 쓰지 않고 Pi3 토큰 특징만 씀(점 지도를 위치 인코딩으로 넣는 변형은 표 3에서 열세) |
| `dinov2/` | 의미 특징 갈래. 표 3에서 DINOv2 제거 시 mIoU −0.075 |
| `sam2/`, `sam3/` | 표 4의 자동 주체 마스크 도구(SAM2). SAM 3은 "개념으로 지정한 모든 인스턴스"를 분할하는 이름 기반 과제로, 이 논문이 의도적으로 피하는 범주 이름 질의에 해당 |
| `depth_anything_3/` | 같은 문제(임의 시점의 일관 기하)를 다른 구조로 푸는 모체 후보. 동결 줄기를 바꾸면 관계 특징이 어떻게 변하는지는 미시험 |
| `clip/`, `siglip/` | 공개 코드는 디코더 안에 SigLIP 텍스트 인코더도 두지만 평가는 Jina 임베딩을 씀(`04` D5). 텍스트-화소 정렬(개방형 어휘)의 계보 |
| `construct_validity/`, `eval_error_bars/`, `little_power/`, `statistical_precipice/` | 이 논문의 벤치마크는 119 질의, 19 장면, 시드 1개입니다. 해당 분석의 점검 항목(군집 표본 오차, 검정력, 시드 분산)을 `03`에 적용 |
| `imagenet_reannotate/` | 자동 라벨의 정밀도(이 논문 67%)가 평가 정답으로 쓰이지 않고 학습 라벨로만 쓰인 설계의 대비. 이 논문은 평가 정답을 사람이 만들었으므로 라벨 오류 문제가 평가 쪽에는 없음 |


## 5. GitHub와 자료 표

| 자료 | 주소 | 확인값 (2026-12-10) |
|---|---|---|
| 공식 코드 | `github.com/minsu1206/RelationVGGT` | 생성 2026-10-22, 마지막 push 2026-12-09, 별 14, 커밋 4개(얕은 clone 해시 `1e0cdd0`), GitHub API 크기 340 KB(얕은 clone 1.7 MB). 라이선스: **PanSt3R 비상업**(GitHub 라이선스 API는 `NOASSERTION`), NOTICE에 Mask2Former MIT, Pi3 BSD-3, DINOv2·DINOv3·VGGT 약관 |
| 체크포인트 | HF `minsu1206/RelationVGGT` | `relationvggt_best.pth`와 `relationvggt_reproduce.pth` 각 208,177,067 바이트(디코더 가중치만). 라이선스 `panst3r-non-commercial`. 다운로드하지 않음(50 MB 한도 초과) |
| 벤치마크 주석 | HF `minsu1206/RelationVGGT-benchmark` | `relationvggt_benchmark_annotations.zip` 2,747,767 바이트(압축 해제 1.07 GB, 마스크 npy). 이미지 없음. **받음**: `data/ann.zip`(gitignore). 질의 메타 JSON만 `data/meta/`에 보관하고 풀어 둔 마스크는 삭제함 |
| 학습 데이터·주석 생성 코드 | 없음 | docs/DATA.md "The generated data is too large to host", 생성 코드는 `TODO(before publishing)`로 남음. README 릴리스 계획의 마지막 항목 미체크 |
| 프로젝트 페이지 | `relationvggt.github.io` | 결과 표가 논문 표 1과 같음, "RelationField also receives the ground-truth target category at test time" 명시, 3D 뷰어의 "Placeholder scene, not a model output" 표기 |
| 동결 의존성 | `yyfz233/Pi3X`, `facebook/dinov2-large`, `google/siglip-base-patch16-224`, `jinaai/jina-embeddings-v3`(리비전 고정) | 평가에 가중치 4개 필요. 이 맥에서는 받지 않음 |
| 상위 코드 | `naver/panst3r` | 별 99, 마지막 push 2026-03-20, 라이선스 `NOASSERTION`(비상업) |
| 선행 코드 | `boschresearch/relationfield` | 별 90, AGPL-3.0, 마지막 push 2025-03-20 |
| 모체 코드 | `yyfz/Pi3` | 별 2,298, BSD-3-Clause, 마지막 push 2026-11-18 |
