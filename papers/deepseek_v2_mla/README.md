# DeepSeek-V2 (arXiv:2405.04434) MLA 분석 노트

DeepSeek-AI의 *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*(arXiv 기술 보고서, 학회 판 없음)를 구현 모드로 분석한 노트입니다. 중심은 MLA(Multi-head Latent Attention)이고 DeepSeekMoE는 파라미터 산술까지만 다뤘습니다. MLA의 원래형과 가중치 흡수형을 순수 PyTorch로 짜고(CPU, pytest 78개), 무작위 초기화한 작은 모듈에서 순전파 성질만 확인했습니다. **학습하지 않았고** 사전학습 가중치나 데이터를 쓰지 않았습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 비독점 배포 라이선스). 공식 GitHub(`deepseek-ai/DeepSeek-V2`, 코드 MIT)와 Hugging Face 모델 코드(Apache-2.0 머리글)는 읽기만 했고 이 폴더에 넣지 않았습니다.

## 결과 요약

- 흡수형과 원래형은 5개 구성에서 최대 오차 4e-15로 같습니다(잠재 RMSNorm이 있어도, 합친 가중치로도). 캐시는 토큰·층당 d_c + d_h^R 원소이고 head 축이 없습니다. 흡수 가중치를 합쳐 저장하면 파라미터가 3.0배(질의)·3.6배(출력)로 늘어 곱셈 순서만 바꿔야 이득이 있습니다.
- "GQA 2.25그룹 상당"은 캐시 원소 수만의 동치(576 = 512 + 64)이고, GQA는 d_c = 2 G d_h인 MLA의 특수한 경우입니다(5개 (H, G)에서 1e-15).
- RoPE를 압축 경로에 넣으면 점수가 상대 위치마다 다른 행렬 M_(j-t)를 거치고 그 모음의 계수가 d_h이며, 위치 무관 흡수 행렬은 상대 오차 1.01로 틀립니다. 분리 RoPE에서는 위치를 모두 1000 옮겨도 출력이 같습니다.
- 초록의 "KV 캐시 93.3% 감소"는 MLA 구조 효과 82.2%(34,560 대 194,560 원소)에 KV 6비트 양자화를 곱한 값(93.34%, 67B를 BF16으로 가정)입니다.
- 원래형 대 흡수형 손익분기는 d_c(d_h + d_v)/(2 d_c - d_h - d_v) = 170.67(head 수와 무관, V2, V3, K2 공통)이 긴 잠재 캐시의 극한입니다. 캐시 없는 인과 prefill에서는 질의당 상승·하강 비용까지 세면 원래형이 모든 길이에서 연산이 적습니다. 소형 무작위 가중치에서 bfloat16 흡수형 오차는 원래형의 0.99-1.03배였습니다.
- 총 파라미터는 구성에서 235,741,434,880으로 공개 가중치 safetensors 합계와 정확히 일치합니다. 활성은 정의에 따라 20.33-21.38B입니다.
- 부록 D Table 9의 "MLA가 MHA보다 낫다"는 단일 실행이고 MLA 모델의 활성 파라미터가 더 적으며 소형에서는 Holm 보정 후 유의한 칸이 없습니다.
- 공식 HF 참조 구현은 잠재 벡터가 아니라 head별로 펼친 K, V(토큰·층당 40,960원소)를 캐시합니다(정적 대조, 실행하지 않음).

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석과 불일치 I1-I7, 계보와 후속 변형, 식 검산·산술·표 재계산, 이후 문헌 C1-C13과 공식 코드 정적 대조 D1-D8 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 78개 |
| `analysis/extend_checks.py`, `extend_results.json` | V2, V2-Lite, V3, K2, 67B의 config.json으로 만든 디코딩 읽기·연산 표와 손익분기 일반식 |
| `analysis/gqa_rope_mla_check.py`, `gqa_rope_mla_check_results.json` | RoPE 있는 GQA를 같은 캐시의 MLA로 쓸 수 있는지(TransMLA 문장 확인, 작은 텐서) |
| `analysis/precision_check.py`, `precision_results.json` | 소형 무작위 가중치에서 float32, bfloat16 흡수형 대 원래형 수치 차이 |
| `analysis/run_checks.py`, `results.json` | KV·파라미터·연산량 표, 표 8·9 z 검정, 두 경로 일치 오차 |

## 재실행

```bash
pip install torch pytest
python3 -m pytest analysis/test_minimal_impl.py -q -p no:cacheprovider
cd analysis
python3 run_checks.py
```

## 출처와 라이선스

- 논문: arXiv 2405.04434v5, arXiv 비독점 배포 라이선스, 기술 보고서. 이 노트에는 논문 그림을 넣지 않았습니다.
- 공식 GitHub 저장소의 코드는 MIT, 모델은 별도 DeepSeek 모델 라이선스입니다. 이 폴더의 구현은 논문 식을 보고 직접 짰고 공식 코드를 복사하거나 실행하지 않았습니다. 층 수·차원 같은 구성 수치만 공개 config에서 옮겼습니다.
