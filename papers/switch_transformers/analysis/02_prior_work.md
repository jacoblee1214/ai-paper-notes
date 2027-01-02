# 02. 계보와 이후 논문, 자료 (Switch Transformers)

범위: 선행 연구는 논문 §1, §6과 참고문헌에서 읽었습니다. 이후 논문 중 ST-MoE, Expert Choice, MegaBlocks, Clark 2022, Wang 2024는 PDF 본문을 읽었고(2027-01-02, 위치는 `04`의 C1–C3, C5, C6, C10), Mixtral, DeepSeekMoE, DeepSeek-V3는 arXiv API로 초록까지만 읽었습니다. 이 저장소의 분석 폴더 `dirmoe/`, `mixture_of_transformers/`, `deepseek_v2_mla/`는 README와 03을 읽었습니다. 웹 검색은 쓰지 않았습니다.

## 1. 계보

```
조건부 계산(Jacobs 1991, Jordan & Jacobs 1994, Eigen 2013)
  └ Sparsely-Gated MoE (Shazeer 2017, arXiv:1701.06538): LSTM 사이 MoE, top-k, 중요도·부하 두 손실
      └ Mesh-TensorFlow MoE 층 (Shazeer 2018), GShard (Lepikhin 2020, arXiv:2006.16668): top-2, 그룹 단위 용량, 단일 균형 손실, 6000억 파라미터 번역
          └ Switch Transformers (이 논문, 2021): top-1, 용량 계수, 식 4의 손실, 선택적 정밀도, 0.1× 초기화, 1.6T
              ├ 안정성·전이: ST-MoE (Zoph 2022, arXiv:2202.08906) z-손실, 설계 지침, 269B
              ├ 라우팅 방식 변경: Expert Choice (Zhou 2022, arXiv:2202.09368), 전문가가 토큰을 고름
              ├ 버림 제거와 시스템: MegaBlocks (Gale 2022, arXiv:2211.15841), 블록 희소 커널로 토큰을 버리지 않음
              ├ 스케일링 법칙: Clark 2022 (arXiv:2202.01169) 라우팅 모델의 통합 법칙, Krajewski 2024 (arXiv:2402.07871) 세분도
              ├ 재사용: Sparse Upcycling (Komatsuzaki 2022, arXiv:2212.05055) 밀집 체크포인트에서 MoE 초기화
              ├ 개관: Fedus & Dean, 희소 전문가 모델 리뷰 (arXiv:2209.01667)
              └ 2024년 이후 오픈 LLM: Mixtral (arXiv:2401.04088) top-2 8 전문가, DeepSeekMoE (arXiv:2401.06066) 세분 전문가 + 공유 전문가,
                 OLMoE (arXiv:2409.02060), 보조 손실 없는 균형 (Wang 2024, arXiv:2408.15664), DeepSeek-V3 (arXiv:2412.19437)
```

## 2. Switch가 정한 것과 바꾼 것

| 요소 | Switch의 선택 | 이후 |
|---|---|---|
| 라우팅 | top-1, 토큰이 전문가를 고름 | Mixtral는 top-2(초록), DeepSeekMoE는 세분 전문가 mK개 활성(초록). Expert Choice는 전문가가 토큰 고름(본문 §4.2: 수렴 2배 이상은 용량 계수 2의 EC를 GShard top-2와 비교한 값이고 Switch top-1과는 용량 계수 1에서도 낫다고만 씀. §6 한계: 자기회귀 생성에 바로 적용하기 어려움). ST-MoE §5.2는 규모를 키우면 top-2가 top-1보다 +0.004 낫다고 하고, Clark 2022는 FLOP 기준으로 K = 1을 권고 |
| 용량 | 용량 계수, 넘치면 버림(잔차 통과) | MegaBlocks는 토큰을 버리지 않고 패딩도 안 하는 블록 희소 커널(본문 §3: top-1 MoE에서 용량 계수 1은 손실 감소 0.15, 버림 없음은 0.26. §6.1 그림 8: Tutel MoE의 가장 효율적인 용량 계수 대비 학습 시간 1.38배, 1.37배, 1.18배 단축(MoE-XS, Small, Medium). 초록의 최대 40%는 Tutel 대비) |
| 부하 균형 | 보조 손실 α·N·Σ f P | DeepSeek-V3와 Wang 2024는 보조 손실 없이 전문가별 편향으로 균형(Wang 2024 §2.2, 표 1·2: 보조 손실 α 훑기에서 작으면 라우팅 붕괴, 크면 성능 저하. 1B 퍼플렉시티 9.56 → 9.50, MaxVio 0.72 → 0.04. 세분 전문가 모델, 시드 분산 표기 없음. DeepSeek-V3는 초록 수준) |
| 안정성 | float32 라우터, 0.1× 초기화, jitter | ST-MoE §3.3은 float32 라우터가 가장 큰 규모에서는 불충분하다고 쓰고 라우터 z-손실을 도입(표 4: 3/3 안정, 품질 −1.741). §3.2 표 3은 XL에서 jitter가 안정성을 높이나 품질을 −1.755에서 −1.777로 낮춘다고 보고 |
| 전이 | 미세조정에서 전문가 dropout | ST-MoE(본문 표 12: ST-MoE-32B가 SuperGLUE 테스트 서버 평균 91.2로 이전 SOTA를 넘었다고 보고, 초록 수준에서 본문 수준으로 확인) |
| 스케일링 | 전문가 수가 가장 효율적인 축 | Clark 2022(본문 §4): 밀집 크기 N과 전문가 수 E의 쌍 법칙(식 1, 7). 식 7의 c > 0이 규모가 클수록 라우팅 이득이 줄어드는 항이고 권고는 N ≤ 1.3B에서 라우팅 사용. 대상은 S-BASE, HASH, RL-R |

## 3. 이 저장소 안의 연결

- `dirmoe/`: DirMoE의 기준선이 "Vanilla MoE (Switch)"입니다. `dirmoe/analysis/03_analysis.md`는 Switch의 top-1이 출력에 게이트 확률 p_a를 곱하므로 라우터 기울기가 O(1)이라고 쓰는데, 이 폴더의 테스트(`test_router_gradient_nonzero_with_top1`)가 그 기울기 경로를 직접 확인합니다. `dirmoe` 표 2의 Switch† 행이 ReMoE 표의 복사라는 발견은 이 논문의 수치와 무관합니다.
- `mixture_of_transformers/`: MoE-4x 기준선의 라우터 FLOPs(층당 2·D·E)를 이 폴더 `03` §6의 라우터 오버헤드(Switch-Base 0.56%, Switch-C 8.0%)와 같은 식으로 셀 수 있습니다.
- `deepseek_v2_mla/`: DeepSeekMoE 구조(공유 2 + 라우팅 160, 6개 활성)의 파라미터 산술이 들어 있습니다. 이 폴더의 `total_params`는 공유 전문가가 없는 Switch 형식이라 DeepSeekMoE 분석에서 확장할 수 있습니다.

## 4. 자료

| 자료 | 주소 | 라이선스·비고 |
|---|---|---|
| 논문 (arXiv v3) | arxiv.org/abs/2101.03961 | arXiv 비독점 배포 라이선스. PDF 첫 쪽에는 "License: CC-BY 4.0" 고지(README) |
| JMLR 출판본 | jmlr.org/papers/v23/21-0998.html | JMLR 23(120):1–39, 2022 |
| Mesh TensorFlow 구현 | github.com/tensorflow/mesh, `mesh_tensorflow/transformer/moe.py` | Apache-2.0. 커밋 `e6798a2610a2c2f4c4cd236d8214422cb1ecc00a`(2027-01-02), `gh api`로 읽음(clone 안 함) |
| flaxformer 라우터 | github.com/google/flaxformer, `flaxformer/architectures/moe/routing.py` | Apache-2.0. 커밋 `399ea3a85e9807ada653fd0de1a9de627eb0acde`, 정적으로 읽음 |
| 체크포인트 | 받지 않음 | 규칙(가중치 다운로드 금지) |
