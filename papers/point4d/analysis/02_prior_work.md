# 02. 계보와 관련 분석: Point4D

## 1. 계보

```
DUSt3R(쌍별 점 지도) → VGGT(다시점 한 번에: 카메라, 깊이, 점 지도, 추적 특징) → Depth Anything 3(DA3: 층 일부만 프레임 간 attention, 깊이+광선)
                                                         │
2D·3D 점 추적: CoTracker(창 반복 갱신) → TAPIR/CoTracker3 → SpatialTracker, DELTA → TAPIP3D, SpatialTrackerV2(반복 정제)
                                                         │
피드포워드 4D: MonST3R → St4RTrack → TraceAnything(궤적 장), Any4D(정규 시점 장면 흐름), 4RC, V-DPM(시점별 동적 점 지도), Flow4R
                                                         │
질의 기반 4D 디코더: D4RT(2D 질의 → 목표 시각·좌표계의 3D 점) ─→ Point4D(3D 질의 + 임의 프레임 서술자 + 청크 연결)
                        긴 영상 정적 재구성: CUT3R, StreamingVGGT, InfiniteVGGT, VGGT-Long(청크+루프), Loger, TTT3R, ZipMap
```

출처는 논문 §2와 참고문헌입니다. Point4D의 새로움은 (1) D4RT의 질의를 2D에서 3D로 바꿔 질의가 영상 평면에서 분리되도록 한 것, (2) 서술자를 질의 프레임에 묶지 않은 것, (3) VGGT-Long류의 청크 이어 붙이기를 4D로 확장하되 정렬은 Sim(3)로, 점 정체성은 "예측 3D 점의 재질의"로 푼 것입니다. 각각은 새 구성 요소라기보다 기존 구성 요소(D4RT 디코더, DA3 백본, Umeyama 정렬)의 조합이며, 논문도 그렇게 밝힙니다(§3 앞머리).

## 2. 가까운 대안

| 방법 | 질의/표현 | 긴 영상 처리 | Point4D와의 차이(논문 §2, §4) |
|---|---|---|---|
| D4RT | 2D 픽셀 질의, 질의 프레임 패치 | 단일 창 | 질의가 영상 평면 위에 있어 재질의 시 재투영 필요. Point4D의 직접 전신 |
| 4RC, V-DPM, Any4D, TraceAnything | 시점별 밀집 점 지도·장면 흐름·궤적 장 | 청크 + "선택 기반 재투영 연결"(부록 D) | 연결을 기준선에 맞게 새로 구현해 평가(표 6) |
| SpatialTrackerV2, TAPIP3D | 희소 질의 + 반복 정제 | 슬라이딩 창 | 느리고 메모리 한계로 밀집 질의 불가(부록 B) |
| CoTracker3 + 깊이/기하 모델(표 2) | 2D 추적기 + 3D 들어올리기 | CoTracker3 자체는 긴 영상을 창 단위로 처리 | 표 2(단일 청크)에만 있고 표 1(긴 영상)에는 없음 |
| VGGT-Long, CUT3R 등 | 정적 장면 | 청크, 메모리 | 점 궤적이 없음. Point4D가 청크 아이디어를 4D로 가져옴 |

## 3. 구성 요소별 출처

| 구성 요소 | 출처 | 메모 |
|---|---|---|
| 백본, 깊이·카메라 헤드 | Depth Anything 3(ViT-g) 가중치로 초기화 | 이 저장소 `depth_anything_3/` |
| 질의 디코더(교차 attention, 질의 간 self-attention 없음) | D4RT | 논문은 "D4RT를 따른다"고 씀 |
| 시간 토큰 | 4RC | §3.1 |
| 청크 정렬 | Umeyama Sim(3) | 공식 코드 `sim3.py`는 Umeyama 1991 구현 |
| 청크 분할 | VGGT-Long | §1 |
| 평가 지표 | St4RTrack, Any4D의 EPE·APD, PointOdyssey의 Survival | §4.1 |
| 학습 데이터 | PointOdyssey, Dynamic Replica, BEDLAM2, Kubric, Waymo(Drivetrack), OmniWorld, ScanNet 등 | 표 4 |

## 4. 이 저장소의 관련 분석

| 폴더 | 관계 |
|---|---|
| `cotracker/` | 점 추적의 출발점. CoTracker3는 이 논문의 표 2에서 2D 추적기 기준선(+ 깊이 모델)으로 쓰임. 긴 영상은 창 단위로 처리하는 방식이라 청크 연결과 비교 가능한 설계 |
| `vggt/` | 다시점 피드포워드 기하 백본. Point4D의 청크 연결 아이디어(VGGT-Long)와 프레임·전역 attention 구조의 뿌리. 정적 재구성의 평가 설계와 대조 |
| `dust3r/` | 피드포워드 3D 재구성의 출발점. 쌍별 정렬 대 청크 Sim(3) 정렬 |
| `depth_anything_3/` | Point4D의 백본·초기화. 깊이·자세 성능(표 5)이 DA3와 같은 수준이라는 주장의 기준 |
| `relation_vggt/` | VGGT 계열 기하 특징 위에 작업 헤드를 얹는 응용(주체 분할). 기하 백본을 재사용하는 같은 계열 |
| `dead_salmons/` | 질의·특징 사용을 점검하는 통제(섞기, 무작위) 관점. Point4D에서는 서술자·3D 좌표를 섞어 보는 통제가 없음(`03` §8) |

## 5. 공개 자료 표(2026-12-24 확인)

| 항목 | 값 |
|---|---|
| 코드 | `github.com/point-4d/Point4D`, MIT, 커밋 `4da8153`(2026-09-09 마지막 push), 별 115, 이슈 2, 전체 33 MB(예제 영상·티저 GIF 30 MB 포함) |
| 내려받은 것 | `point4d/`, `configs/`, `scripts/`, 설정 파일(sparse checkout, 648 KB). 티저 GIF(29.8 MB)와 예제 영상은 받지 않음 |
| 포함 코드 | 추론 전용: 모델 정의(`models/da3_d4rt.py`), 디코더 헤드(`heads/d4rt_head.py`), 긴 영상 추적(`inference/longtrack.py`), 정렬(`sim3.py`), 데모. **학습 코드, 평가 코드, 기준선 코드 없음** |
| 가중치 | `huggingface.co/minsikj/point4d`의 `point4d_final.pt` 5,797,376,562 B(약 5.8 GB, fp32 약 14.5억 파라미터와 일치). 모델 카드·라이선스 표기 없음. 받지 않음 |
| 백본 라이선스 | 코드에 포함된 DA3 소스는 Apache-2.0. 초기화에 쓴 DA3-GIANT 가중치는 Hugging Face에서 **CC BY-NC 4.0**(비상업). Point4D 체크포인트의 라이선스는 명시되지 않아 상업 사용 가능 여부를 확인할 수 없음 |
| 프로젝트 | `point-4d.github.io` |
| 학회 | NeurIPS 2026 스포트라이트(`01` §7) |

## 6. 이 논문을 읽을 때 같이 볼 질문

- 표 1의 기준선이 "추적기 + 깊이" 조합인가? 4D 피드포워드와 반복 3D 추적기만 있고, 2D 추적기 + 깊이 조합은 단일 청크(표 2)에만 있습니다(`03` §3).
- "수백 프레임"의 근거는 무엇인가? 평가는 150–500프레임이며 청크 처리 덕입니다. 메모리·속도 수치는 그림 7(로그 축, 단일 청크)뿐입니다(`03` §7).
