# 02. 선행 연구, 대안, 구성 요소 출처

## 1. 계보

| 단계 | 연구 | SAM 3에 남은 것 |
|---|---|---|
| 이미지 프롬프트 분할 | SAM (Kirillov 2023) | 클릭·박스·마스크 프롬프트(PVS), SA-1B, 마스크 디코더 설계 |
| 영상 프롬프트 분할 | SAM 2 (Ravi 2024, 이 저장소 `sam2/`) | 추적기 전체(메모리 어텐션, 메모리 인코더, 객체 포인터, 가림 헤드), 모델-루프 데이터 엔진 방식, SA-V 계열 영상 데이터 |
| 개념 검출 | DETR / MDETR (Carion 2020, Kamath 2021), DAC-DETR, 하이브리드 매칭 | 검출기 골격, 텍스트 조건 질의. MDETR 저자(Carion, Kamath)가 SAM 3 저자 |
| 열린 어휘 검출 | OWL-ViT/OWLv2, GLIP, Grounding DINO, LLMDet, APE, DINO-X, T-Rex2 | 기준선 |
| 정렬된 비전·언어 백본 | Perception Encoder(PE, Bolya 2025) | 인코더(450M + 300M), 5.4B 쌍 대조 사전학습 |
| 점 추적·다객체 추적 | tracking-by-detection(SORT, ByteTrack), TrackFormer 등 | "검출기와 추적기의 충돌" 논거(§7), T-by-D 기준선 |

SAM 3의 새로움은 (a) 과제 정의와 벤치마크, (b) 존재 헤드, (c) 데이터 엔진에서 AI 검증자가 사람 검증을 대체하는 구성입니다. 검출기 골격과 추적기는 기존 부품입니다.

## 2. 구성 요소별 출처

| 요소 | 출처 | 새로움 |
|---|---|---|
| 정렬 이미지·텍스트 인코더 | PE (arXiv:2504.13181) | 기존 |
| 윈도 + 일부 전역 어텐션, RoPE | ViTDet(Li 2022), Hiera 계열 | 기존 |
| 박스-픽셀 상대 위치 편향 | Lin 2023 | 기존 |
| 마스크 헤드 | MaskFormer(Cheng 2021) | 기존 |
| 반복 상자 정제, look-forward-twice | Deformable DETR, DINO | 기존 |
| winner-takes-all 모호성 전문가 | SAM 1·2의 다중 마스크 출력 | 확장(K=2 + 선택 헤드) |
| **전역 존재 토큰** | 이미지 수준 분류와 위치 분리. 유사 아이디어는 GLIP/OWL의 이미지 수준 점수, DETR의 no-object 클래스 | 이 논문의 기여로 제시(표 9a +1.5 cgF1) |
| 추적기 | SAM 2 | 시간 규칙(확인 지연, 재프롬프트)을 더함 |
| 데이터 엔진 | SAM 1·2 엔진 | AI 검증자(MLLM 미세조정), 온톨로지 채굴, 어려운 음성 제안 |
| cgF1, IL_MCC | MCC(Matthews 1975), COCO 평가 | 새 조합(식 3) |
| pHOTA | HOTA(Luiten 2021) | 영상-NP 쌍을 독립 샘플로 재매핑 |
| Object Multiplex(v2 부록 H) | 데이터 멀티플렉싱(Murahari 2022) | SAM 3.1 릴리스에 같이 들어감 |

## 3. 가까운 대안

- **OWLv2 / Grounding DINO / LLMDet + SAM**: 상자 검출기에 SAM 1을 붙여 마스크를 얻는 조합. SAM 3는 이 조합 대비 종단 학습 마스크 헤드와 존재 헤드를 갖습니다.
- **MLLM 분할**(Gemini 2.5, Molmo, LISA 계열): 지시문과 추론에 강하고 일관된 모든 인스턴스 완전 분할에는 약함(표 1, 30). SAM 3 Agent는 둘을 결합.
- **GLEE**: 열린 어휘 이미지·영상 분할. 예시와 상호작용이 없음.
- **SAM 2 계열 후속**(SAM2Long, SAMURAI, SeC): VOS 기준선(표 6).
- 아직 확인하지 못한 후속: SAM 3 위에 얹은 연구 다수(이 저장소 `sam2/` 02 참조). 본 분석에서는 새로 찾지 않았습니다.

## 4. 이 저장소와 이웃 저장소의 관련 분석

| 폴더 | 관계 |
|---|---|
| `sam2/`(105) | 직접 선행. 추적기와 데이터 엔진 구조, 표준오차 가정 방식, 공개 코드 대조 방식을 이어서 씀 |
| `depth_anything_v2/`(106), `vggt/`(107), `cotracker/`(108), `dust3r/`(109) | 같은 8축 비전. 로봇 인식 파이프라인에서 분할(SAM 3) + 깊이 + 점 추적 + 3D 재구성이 조합됨. `depth_anything_3/`(253)는 동시 진행 |
| `mae/`(88), `vit_registers/`(71), `simclr/`(87) | 비전 인코더. PE는 SAM 3의 인코더이고 대조 정렬 사전학습 계열(SimCLR 계통) |
| 5축 `critique_mechanism/`(261), `reward_hacking_bench/`(258) | AI 검증자·판정자가 오수락을 데이터로 흘리는 문제와 같은 구조 |

## 5. 자료 표 (2026-12-05 확인, `gh api`)

| 저장소 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|
| facebookresearch/sam3 | NOASSERTION(SAM License, 별도 파일) | 12,457 | 2026-11-17 | 이 분석의 대상. 가중치는 HF 수동 승인(gated: manual) |
| facebookresearch/sam2 | Apache-2.0 | 20,285 | 2026-05-30 | 선행 |
| IDEA-Research/GroundingDINO | Apache-2.0 | 10,785 | 2024-08-12 | 기준선 |
| iSEE-Laboratory/LLMDet | Apache-2.0 | 635 | 2026-02-04 | 기준선 |
| facebookresearch/perception_models | Apache-2.0 | 2,424 | 2026-04-13 | PE 백본 |
| IDEA-Research/T-Rex | NOASSERTION | 2,720 | 2025-10-15 | 예시 프롬프트 기준선 |
| HF facebook/sam3, facebook/sam3.1 | 별도 라이선스, gated(manual) | | 2025-11-20 / 2026-03-27 | 체크포인트 크기는 접근 승인 없이는 HEAD가 401이라 확인하지 못함 |
| HF datasets facebook/SACo-Gold, SACo-Silver, SACo-VEval | 별도 라이선스, gated(manual) | | 2025-11-17 | 벤치마크 정답 파일. 받지 않음 |
