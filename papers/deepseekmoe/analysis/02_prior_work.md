# 02. 계보와 이후 논문, 자료 (DeepSeekMoE)

범위: 선행 연구는 논문 §6(출판본)과 참고문헌에서 읽었습니다. 이후 논문 중 Krajewski 2024, Efficiency Leverage, Demons in the Detail, OLMoE는 2027-01-02에 PDF 본문을 읽었고(§3 표에 절·표 번호를 적음), 나머지는 arXiv API로 **초록까지만** 읽어 본문 수치를 확인한 것이 아닙니다. 이 저장소의 분석 폴더 `switch_transformers/`, `deepseek_v2_mla/`, `dirmoe/`는 README와 03, 04를 읽었습니다. 웹 검색은 쓰지 않았습니다(arXiv API, ACL Anthology 페이지, `gh api`, Hugging Face 파일 읽기).

## 1. 계보

```
조건부 계산(Jacobs 1991, Jordan & Jacobs 1994)
  └ Sparsely-Gated MoE (Shazeer 2017): top-k, 중요도·부하 손실
      ├ GShard (Lepikhin 2020, arXiv:2006.16668): top-2, 그룹 단위 용량, 단일 균형 손실
      │   └ Switch Transformers (Fedus 2021, arXiv:2101.03961): top-1, 용량 계수, 식 4의 손실     → 이 저장소 Switch 분석
      ├ 고정·안정 라우팅: Hash Layer (Roller 2021), StableMoE (Dai 2022, 같은 1저자)
      ├ Expert Choice (Zhou 2022, arXiv:2202.09368), ST-MoE (Zoph 2022, arXiv:2202.08906)
      ├ 공유·잔차 전문가의 원형: DeepSpeed-MoE (Rajbhandari 2022), Elbayad 2023  (논문 §3.2가 "원형은 이들에게 돌린다"고 적음)
      └ DeepSeekMoE (이 논문, 2024-01-11): 세분화 mN 중 mK + 공유 K_s + 전문가·장치 단위 균형 손실
          ├ DeepSeek-V2 (arXiv:2405.04434): 공유 2 + 라우팅 160, 6 활성, 장치 제한 라우팅 M = 3, 세 가지 균형 손실 (`deepseek_v2_mla/` 03 §7, 01)
          ├ DeepSeek-V3 (arXiv:2412.19437): DeepSeekMoE 유지 + 보조 손실 없는 균형(초록)
          ├ 균형 손실 쪽: 보조 손실 없는 균형 (Wang 2024, arXiv:2408.15664), 글로벌 배치 균형 손실 (Qwen 팀, arXiv:2501.11873)
          ├ 세분도 스케일링 법칙: Krajewski 2024 (arXiv:2402.07871), Joint MoE Scaling Laws (arXiv:2502.05172), Efficiency Leverage (arXiv:2507.17702)
          ├ 극단적 세분화: PEER (arXiv:2407.04153), 100만 개 이상의 작은 전문가
          └ 오픈 모델: OLMoE (arXiv:2409.02060), Qwen3 MoE (arXiv:2505.09388), Kimi K2 (arXiv:2507.20534)
```

동시대 비교: Mixtral 8x7B(arXiv:2401.04088, 2024-01-08)는 DeepSeekMoE보다 사흘 앞서 나왔고 top-2 of 8의 조대한 구조를 택했습니다. 두 논문은 서로를 참조하지 않습니다(DeepSeekMoE 초판 참고문헌에 Mixtral이 없음).

## 2. 구성 요소별 출처

| 요소 | 출처 | 이 논문이 바꾼 것 |
|---|---|---|
| top-K 게이트(softmax 후 상위 K, 재정규화 없음) | Shazeer 2017, GShard | 재정규화를 하지 않음(공개 설정 `norm_topk_prob=False`). K가 커졌으므로 게이트 합 ≈ K'/N'로 작아짐(`03` §4) |
| 보조 균형 손실 α Σ f_i P_i | Switch 식 4, GShard | f에 N'/K'를 곱해 k-hot에서도 균등 값 1. 시퀀스 단위로 계산(T = 시퀀스 길이) |
| 공유(항상 켜진) 전문가 | DeepSpeed-MoE(Rajbhandari 2022), Elbayad 2023: 논문 §3.2가 원형으로 인용함(두 논문 본문은 읽지 않음) | 공유 전문가를 K_s개로 늘리고 "공통 지식 격리"라는 동기를 붙임. 공유가 라우팅 활성 수를 K_s만큼 줄이는 식으로 계산량을 고정 |
| 세분화(전문가를 1/m로 쪼개고 mK개 활성) | 없음(논문이 새 요소로 주장) | 같은 총·활성 파라미터에서 라우터 행은 m배, 조합 수는 C(mN, mK). 이후 Krajewski 2024가 "세분도(granularity)"로 스케일링 법칙을 세움(초록) |
| 장치 단위 균형 손실 | GShard의 용량·그룹과 다른 수단 | 장치 그룹 평균 f'와 합 P'. 출판본에서 삭제 |

## 3. 이후 논문이 무엇을 바꿨나 (Krajewski, Efficiency Leverage, Demons, OLMoE는 본문을 읽음(2027-01-02), 나머지는 초록까지)

| 주제 | 이후 논문 | 말하는 것 | 이 논문과의 관계 |
|---|---|---|---|
| 세분도 | Krajewski 2024 (§3, §5.1 식 4, §7, 표 2) | 세분도 G를 변수로 넣은 스케일링 법칙. G가 커질수록 손실이 양의 상수로 수렴하며 줄고(식 4), 최적 G는 계산 예산이 클수록 큼. G = 64(d_model = 256)에서는 하락. 비용은 FLOPs로만 모형화하고 통신은 넣지 않음. 공유 전문가는 다루지 않음 | C1 방향 지지 |
| 세분도와 공유 비율의 최적 | Efficiency Leverage (2507.17702, §4.1.2–4.1.3, §6.1) | 활성 비율과 총 계산 예산이 멱법칙으로 효율을 정하고 세분도는 U자형(최적 약 12, G = 2d_model/d_expert 정의), 공유 비율도 U자형(0은 대체로 나쁘고 낮은 0 초과 값이 최적, "공유 1개" 권고). Krajewski와 다른 결론의 이유를 정의·하이퍼파라미터·기준 희소도로 설명 | "세분화할수록 항상 좋다"(논문 한계 절)는 단서 필요. 공유 2개(16B의 25%)는 권고보다 높음 |
| 극단적 세분화 | PEER (2407.04153) | 100만 개 이상의 작은 전문가, 곱 키 검색. 밀집 FFN과 조대한 MoE보다 성능·계산 균형이 낫다고 주장 | 세분화 방향의 끝점. 통신·균형 문제는 다른 형태 |
| 균형 손실 | 보조 손실 없는 균형 (2408.15664) | 큰 보조 손실은 **간섭 기울기**를 만들어 성능을 해치므로 전문가별 편향을 갱신해 균형을 맞춤 | 논문도 16B에서 α를 0.001로 낮춘 이유로 같은 현상을 언급(§5.1) |
| 균형 손실의 배치 범위 | Demons in the Detail (2501.11873, §4.2 표 1, 그림 1) | 마이크로 배치 균형 손실은 사실상 시퀀스 단위라 토큰이 모든 전문가에 고르게 가도록 강제해 **전문화를 막는다**. 글로벌 배치로 계산하면 평균 PPL이 0.08–0.18 낮아지고(세분 + 공유 4개 구조, 단일 실행) 도메인별 전문가 빈도가 갈림 | DeepSeekMoE의 기본 구현이 시퀀스 단위(`seq_aux = True`). 전문화를 목표로 하는 논문이 시퀀스 단위 손실을 쓴 셈(`04` C7) |
| 채택 | DeepSeek-V2, V3 | 두 모델 모두 DeepSeekMoE 사용(초록). V3는 보조 손실 없는 균형 | 구조는 유지, 균형 수단은 교체 |
| 오픈 모델 | OLMoE (2409.02060, §4.1.2–4.1.6, §5.3, 표 4) | 세분화 이득과 수익 체감, 공유 전문가는 이득 없음(오히려 약간 나쁨), 보조 손실 없이는 붕괴, 도메인 전문화가 높음. DeepSeekMoE-16B를 표 4에서 능가하나 5T 대 2T 토큰 | 세분화 서술은 지지, 공유 전문가 서술은 엇갈림(`04` C2). 전문화 분석은 공유 없는 구조에서의 관찰 |

## 4. 이 저장소의 관련 폴더

- **`switch_transformers/`:** 이 폴더의 코드를 확장했습니다. `route_top1`을 `topk_route`(정렬 기반 top-K, 게이트 재정규화 옵션), `load_balance_loss`를 `expert_balance_loss`(f = N'/(K'T))로 옮겼고, `expected_drop_fraction`을 `expected_drop_fraction_topk`(정확한 이항 합, 배정 단위)로 확장했습니다. Switch 분석의 코드는 사본 `switch_route_top1`, `switch_load_balance_loss`로 남겨 m = 1, K_s = 0, K = 1일 때 같은 결과가 나오는지 시험합니다. `switch_transformers/` 폴더가 있으면 실제 파일과도 대조합니다(`03` §3, 테스트 `test_cross_check_against_real_switch_folder_if_present`).
- **`deepseek_v2_mla/`:** 이 구조를 쓰는 다음 모델(공유 2 + 라우팅 160, 6 활성)의 236B·21B 산술(03 §7)은 그쪽이 다뤘고 여기서는 DeepSeekMoE 16B·145B 설정의 산술을 같은 방식으로 다시 셌습니다. V2의 장치 제한 라우팅(M = 3)은 우리가 계산한 "세분화가 늘리는 통신 대상 장치 수"(`03` §5)에 대한 대응책입니다.
- **`dirmoe/`:** 미분 가능 라우터(Dirichlet)를 다룬 논문이라 라우터의 선택 규칙이 다릅니다. 이 폴더의 균형 손실 논의(하한이 1이 아님)는 그쪽이 지적한 "균형 지표 부재"와 같은 방향입니다. `dirmoe/02`는 이 폴더가 없다는 이유로 라우터 계보를 논문 본문에서 읽었다고 적었으므로, 이제 MoE 계보의 한 칸(세분 + 공유)을 저장소 근거로 채울 수 있습니다.
- **`mixture_of_transformers/`:** 모달리티로 정한 고정 분리라 학습된 라우터가 없는 쪽입니다. 공유 전문가(항상 켜짐)와 대비됩니다.

## 5. GitHub·자료 (2027-01-02 확인)

| 자료 | 라이선스 | 상태 | 비고 |
|---|---|---|---|
| `github.com/deepseek-ai/DeepSeek-MoE` | 코드 MIT(`LICENSE-CODE`), 모델은 별도 `LICENSE-MODEL` | 별 2,015, 마지막 push 2024-01-16, 기본 브랜치 `main`, 커밋 `66edeee5a4f75cbd76e0316229ad101805a90e01` | README, `DeepSeekMoE.pdf`(arXiv PDF와 같은 733,666바이트), `finetune/`. **모델 구조 코드 없음** |
| `huggingface.co/deepseek-ai/deepseek-moe-16b-base` | 모델 라이선스는 Hub 메타데이터에 비어 있고 저장소 `LICENSE-MODEL`을 따름 | 수정일 2024-01-12, 리비전 `521d2bc4fb69a3f3ae565310fcc3b65f97af2580` | safetensors 파라미터 합 16,375,728,128(BF16), 체크포인트 약 32.8 GB. **받지 않음.** 구조 파일 `modeling_deepseek.py`(72,728바이트), `configuration_deepseek.py`, `config.json`만 읽음 |
| ACL Anthology `2024.acl-long.70` | CC BY 4.0(사이트 하단 안내, 2016년 이후 자료) | DOI 10.18653/v1/2024.acl-long.70 | 출판본 PDF 644,585바이트 |
