# 02. 계보와 관련 분석: OVGGT

## 1. 계보

```
DUSt3R(쌍별 점 지도) → VGGT(전 프레임 전역 어텐션, 카메라·깊이·점 지도) ─┐
                                                                    ├→ StreamVGGT(시간 인과 어텐션 + KV 캐시 전부 보관) → OVGGT(고정 예산 KV 캐시 + 앵커)
CUT3R·TTT3R(재귀 상태), Point3R(포인터 메모리), Spann3R(공간 메모리)  ─┘          ↑ 같은 줄기: Evict3R(어텐션 지도 기반 퇴출), InfiniteVGGT(키 다양성 기반 고정 예산)
LLM 쪽: StreamingLLM(싱크 + 최근 창), H2O·SnapKV류 점수 기반 KV 퇴출, AdaKV(층별 예산), Representation Shift(FFN 입출력 이동량으로 토큰 압축)
```

출처는 논문 §1, §2, §3.2와 참고문헌 [5], [10], [17], [43], [45]입니다. 논문이 "OVGGT가 새로 하는 것"으로 세우는 것은 (1) FFN 잔차 크기를 퇴출 점수로 쓰는 것(FlashAttention과 양립), (2) 점수 지도의 2D 평활, (3) 좌표계 앵커 보호(DAP)입니다.

## 2. 구성 요소별 출처 (논문 인용으로 확인한 범위)

| 구성 요소 | 출처 | 메모 |
|---|---|---|
| 시간 인과 전역 어텐션 + KV 캐시 | StreamVGGT [45] | 가중치를 그대로 씀. 이 논문의 모든 수치는 StreamVGGT 체크포인트 위 |
| FFN 잔차로 토큰 중요도 | Representation Shift [5] (Choi 외, ICCV 2025)로 보임(추정) | 논문 §3.2는 [5]를 토큰 압축의 "출발점"으로만 인용하고 점수를 거기서 가져왔다고 쓰지 않습니다. 공개 코드는 이 점수를 `repr_shift`라 부르고 docstring이 "Representation Shift"라고 적습니다. [5] 본문은 이 분석에서 읽지 않았습니다 |
| 키 다양성 점수 d_i = 1 − cos(k_i, k̄), 층별 예산 | InfiniteVGGT [43] | 과거 토큰 점수와 층 예산을 그대로 가져옴(§3.2 "Following [43]") |
| 어텐션 기반 퇴출 비교 | Evict3R [17] | FlashAttention 비호환(어텐션 지도 실체화), 예산 맞춘 변형 Evict3R† 사용 |
| 고정 예산 + 첫 토큰 보호 | StreamingLLM(싱크 + 최근 창) | **논문은 인용하지 않음.** 구조가 가장 가깝다(아래 §3) |
| Long3D 데이터와 평가 | InfiniteVGGT [43] | 최대 10,000프레임 시퀀스 |

## 3. 가까운 대안과 이 저장소 분석과의 관계

| 대상 | 관계 |
|---|---|
| `../vggt/`(03 §2) | 전역 어텐션 MAC은 N = 20.6에서 선형층과 같아지고 메모리는 프레임당 194.7 MB로 직선이었습니다. OVGGT의 전제(전역 어텐션이 길이에 지배적, 프레임당 K·V 보관이 선형)와 같은 산술이고, 이 분석의 `cache_cost.py`는 StreamVGGT 쪽에서 교차점 19.7프레임을 따로 얻어 맞습니다(전역 어텐션 24개 층만 셈) |
| `../relation_vggt/` | VGGT 계열을 바꾸는 다른 방식(관계 분할). 같은 VGGT 가중치를 건드리지 않고 상위에 얹는 쪽이라 OVGGT처럼 "추론 시 캐시만 바꾸는" 접근과 구분됩니다. 벤치마크 크기·절제 노이즈 점검 방식을 따릅니다 |
| `../streamingllm/` | 고정 캐시 = 싱크 토큰 s개 + 최근 창. OVGGT의 DAP "전역 초기 앵커 = 첫 프레임 전체 토큰 1,041개"가 싱크 역할을 하고, 점수 기반 선택이 최근 창을 대신합니다. **최근 창만(+ 첫 프레임) 쓰는 기준선은 OVGGT에 없고**(`03` §3), 공개 코드에는 `window_protect_frames` 인자가 있으나 기본 0이며 결과가 보고되지 않았습니다 |
| `../attention_sink_emerges/` | sink가 key bias처럼 작동하고 첫 토큰에 생김(softmax 정규화 탓). OVGGT에서 첫 프레임 보호가 효과가 큰 이유 후보지만 **직접 시험한 것은 없고 가설**입니다. FFN 잔차 크기가 sink 토큰을 높게 칠지는 알 수 없음 |
| `../point4d/`(349) | 긴 영상 처리를 "청크 + Sim(3) 정렬 + 점 재질의"로 푸는 쪽. OVGGT는 같은 문제를 "하나의 스트림 + 상수 캐시"로 풂. 평가 시퀀스 수·구간이 논문에 없다는 점도 같음 |
| `../lingbot_map/`(350) | 읽지 않음(진행 중) |
| `../depth_anything_3/`, `../dust3r/` | 계보의 위쪽. DA3는 층 일부만 프레임 간 어텐션, DUSt3R는 쌍별 |
| `synthesis/axis10_agents.md` | 읽기만 함. 이 논문과 직접 닿지 않음(에이전트 축) |

## 4. 자료 표

| 자료 | 주소 | 라이선스 | 별 | 마지막 push | 크기 | 받음 |
|---|---|---|---|---|---|---|
| 논문 PDF v3 | arxiv.org/abs/2603.05959 | arXiv 비독점 배포 | - | - | 33.9 MB | 받음(gitignore) |
| 공식 코드 | github.com/VAISR/OVGGT | NOASSERTION(LICENSE.txt: CC BY-NC-SA 4.0, StreamVGGT 상속 표기) | 60 | 2026-09-02 | 6.5 MB(`repo/` 23 MB: 얕은 clone, 예제 이미지와 `lib/gsplat_cuda.so` 12 MB 포함) | clone 커밋 `43304e4`, 실행 안 함 |
| 프로젝트 페이지 | vaisr.github.io/OVGGT | - | - | - | - | 열지 않음 |
| StreamVGGT 체크포인트 | huggingface.co/lch01/StreamVGGT | 미확인 | - | - | 수 GB(추정) | 받지 않음 |
| 평가 데이터(7-Scenes, NRGBD, ETH3D, Long3D, Bonn, KITTI, TUM, ScanNet) | 각 사이트 | 각자 | - | - | GB 단위 | 받지 않음 |
| 시퀀스별·장면별 결과 | 없음 | - | - | - | - | 공개되지 않음 |

## 5. 이 논문과 가장 가까운 비교 대상이 하는 일 (논문 §4 기준)

- **Evict3R†**: 같은 StreamVGGT 위에서 예산을 OVGGT와 맞춘 변형. 어텐션 지도를 만들어 FlashAttention을 못 씀.
- **InfiniteVGGT**: 기본 예산이 커서 VRAM이 높음(그림 6: 예약 약 19 GB). 키 다양성만으로 점수.
- **StreamVGGT(전체 캐시)**: 200프레임에서 OOM이라 긴 길이에는 기준이 없음.
- **TTT3R, CUT3R, Point3R, Spann3R**: 재귀 상태·메모리 방식. 표 1에서 OVGGT에 지거나 크게 뒤짐. 부록 F에 "원 구현은 전 프레임을 GPU에 올려서 순차 인코딩으로 고쳤다"는 적응이 있음(공정성 점검 필요).
