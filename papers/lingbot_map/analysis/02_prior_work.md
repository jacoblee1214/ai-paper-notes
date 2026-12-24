# 02. 계보, 가까운 대안, 이 저장소와의 관계

작성일 2026-12-24. 계보와 기준선의 출처는 논문 참고문헌 목록(v3)이고, arXiv 번호는 논문에 적힌 것만 썼습니다. GitHub 정보는 `gh api`(2026-12-24), 체크포인트 크기는 Hugging Face API입니다. 웹 검색은 쓰지 않았습니다.

## 1. 계보 (이전)

| 구성 요소 | 출처 | 이 논문과의 관계 |
|---|---|---|
| 점 지도, 쌍 회귀 | DUSt3R (arXiv:2312.14132) | 이 저장소 `../dust3r/`. 두 장씩 풀고 정렬하던 방식. 이 논문은 "오프라인 전체 정규화가 스트리밍과 맞지 않는다"며 앵커로 대체 |
| 다중 뷰 피드포워드 트렁크 | VGGT (arXiv:2503.11651, CVPR 2025) | 이 저장소 `../vggt/`. 프레임·전역 어텐션 교대 24층, 카메라·DPT 헤드, register 4개를 그대로 가져와 전역 어텐션을 GCA 마스크로 교체. 1단계 가중치도 이 골격(공개 `lingbot-map-stage1.pt`는 VGGT 모델에 올릴 수 있다고 README에 있음) |
| 백본 | DINOv2-L (arXiv:2304.07193) | `../dinov2/` |
| 상대 자세 손실 | π³ (arXiv:2507.13347) | 식 2의 창 안 모든 쌍 손실 |
| 깊이 헤드, 불확실도 손실 | DPT, VGGT/DUSt3R의 우연 불확실도 | 식 1의 L_depth |
| 비디오 RoPE | Wan 비디오 모델 보고서(논문 [72]) | 궤적 메모리 토큰의 시간 순서 |
| paged KV 캐시 | vLLM의 PagedAttention [28] | 이 저장소 `../pagedattention/`. FlashInfer 위에서 구현(3.4절) |
| 문맥 병렬 | Ulysses [22] | 320뷰 학습의 메모리 병목 대응 |
| 평가 틀 | Depth Anything 3 (arXiv:2511.10647) | `../depth_anything_3/`. ETH3D 설정을 따름(5.1절), 오프라인 기준선 |

## 2. 가까운 대안 (논문 본문에서)

| 계열 | 방법 | 논문의 평가 | 우리 메모 |
|---|---|---|---|
| 재귀 상태 | CUT3R, TTT3R(테스트 시점 학습으로 망각 완화) | 표 2–4, 6 | 압축형. Oxford 조밀에서 ATE 32.47, 25.05 |
| 인과 어텐션 + 캐시 | StreamVGGT (arXiv 번호는 논문에 없음, ICLR 2026), Stream3R(ICLR 2026), Wint3R(카메라 토큰 풀, ICLR 2026), InfiniteVGGT(arXiv:2601.02281) | 표 2–4, 6 | 같은 VGGT 골격의 가장 가까운 경쟁자. Stream3R-w는 창 변형 |
| SLAM 결합 | VGGT-SLAM, MASt3R-SLAM, VGGT-Long(arXiv:2507.16443) | 표 5의 VGGT-Long만 | 키프레임·포즈 그래프가 손 규칙. 두 방법은 표에 없음 |
| 최적화 | DROID-SLAM, MegaSAM, ViPE(arXiv:2508.10934) | 표 2, 5 | ViPE는 Oxford 희소 ATE 10.52 |
| 긴 시퀀스 오프라인 | LoGeR(arXiv:2603.03269), Scal3R, ZipMap | 관련 연구에서 언급만, **표에 없음** | 가장 가까운 "긴 시퀀스" 경쟁자인데 비교 없음. 테스트 시점 학습을 쓰므로 설정이 다르다는 것이 저자 입장 |
| 후속 | LingBot-Map 2.0(`Robbyant/lingbot-map-v2`), Map2SLAM(실시간 SLAM) | README 소식란 | 논문 이후 자료. 라이선스는 NOASSERTION/Apache-2.0 |

## 3. 구성 요소별 출처 (새 것과 가져온 것)

| 요소 | 새로움 |
|---|---|
| 앵커 + 창 + 궤적 메모리 세 문맥 | 새 조합. 개별 요소는 앞선 것이 있음: 앵커/싱크는 `../streamingllm/`의 싱크 토큰과 같은 역할(초기 토큰을 영구 보존), 창은 슬라이딩 윈도, 6토큰 요약은 StreamVGGT류의 특수 토큰 캐싱과 유사. 이 저장소 관점에서는 "싱크 + 윈도 + 압축 기록"의 3D 버전 |
| 6토큰 요약이 장기 드리프트를 줄임 | 표 7의 추가 이득은 ATE 7.88 → 7.46(−5%), 1회 학습 |
| 창 안 상대 자세 손실 | π³에서 옴 |
| 점진적 뷰 커리큘럼 24 → 320 | 학습 기법. 효과를 분리한 절제는 없음 |
| 앵커 스케일 정규화 | 학습 때 정답을 앵커 점군 평균 거리로 나눔 |
| Habitat 교차 방 렌더링 데이터 | 부록 A. 효과를 분리한 절제 없음 |

## 4. 이 저장소와의 관계

- `../vggt/`: 같은 골격의 오프라인 원형. VGGT 분석의 "프레임 수가 늘면 메모리가 이차"와 이 논문의 GCA가 직접 맞물립니다.
- `../relation_vggt/`: VGGT 계열이지만 관계 분할 쪽이고 다룬 문제가 다릅니다.
- `../streamingllm/`, `../attention_sink_emerges/`: 앵커 문맥이 싱크 토큰과 같은 이유로 필요한지(첫 프레임 고정이 스케일 기준을 줌)와 비교할 수 있는 LLM 쪽 개념.
- `../pagedattention/`: paged KV 캐시를 3D 스트리밍에 옮긴 구현 근거.
- `../depth_anything_3/`: 오프라인 최강 기준선(DA3)이자 평가 틀.
- 이 저장소에 기존 스트리밍 3D 분석(CUT3R, StreamVGGT 등)은 없습니다.

## 5. GitHub와 자료 (2026-12-24, `gh api`·HF API)

| 자료 | 주소 | 라이선스 | 별 | 마지막 push | 크기 |
|---|---|---|---|---|---|
| 공식 코드 | github.com/robbyant/lingbot-map | Apache-2.0(LICENSE.txt 확인) | 19,724 | 2026-12-10 | 저장소 375 MB(예제 이미지가 대부분), 분석에 쓴 소스·벤치마크 22 MB |
| 체크포인트 | huggingface.co/robbyant/lingbot-map | 모델 카드 license 필드 없음(None) | 다운로드 39,310 | - | `lingbot-map.pt` 4.63 GB, `lingbot-map-long.pt` 4.63 GB, `lingbot-map-stage1.pt` 4.76 GB, `skyseg_batch.onnx` 176 MB (받지 않음) |
| 2.0 코드 | github.com/Robbyant/lingbot-map-v2 | NOASSERTION | 835 | 2026-12-15 | 39 MB |
| Map2SLAM | github.com/robbyant-research/Map2SLAM | Apache-2.0 | 76 | 2026-12-04 | 29 MB |

- 공식 코드 커밋은 `238d9d7`입니다. `repo/`에 sparse checkout(소스·벤치마크·스크립트만, 예제 이미지와 논문 PDF 제외)으로 두었고 실행·설치는 하지 않았습니다.
- README는 `lingbot-map.pt`를 "논문, 벤치마크, 오프라인 데모에 쓴 균형 체크포인트"로 소개하고, `lingbot-map-long.pt`는 표에 설명이 없습니다(논문에도 없음).
- 논문 PDF는 arXiv에서 받았고(17.8 MB, 25 MB 미만이라 커밋), 저장소의 `lingbot-map_paper.pdf`(17.8 MB)는 받지 않았습니다.
