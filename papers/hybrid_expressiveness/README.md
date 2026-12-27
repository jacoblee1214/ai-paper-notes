# Hybrid Expressiveness (arXiv:2602.01763) 분석 노트

Ye, He, Liao, Wu, Lu(ICML 2026)의 *A Provable Expressiveness Hierarchy in Hybrid Linear-Full Attention*을 구현 모드로 분석한 노트입니다. L-순차 함수 합성(다단계 검색)을 (L+1)층 full attention은 풀지만 L-1개의 full 층과 층마다 2^{3L^2}개의 선형 층을 쌓은 하이브리드는 풀 수 없다는 정리(정리 1.1)를 다룹니다. 손으로 정한 softmax 가중치로 (L+1)층 구성을 PyTorch에 짜서 작은 크기의 입력을 전부 열거해 확인하고(CPU, pytest 94개), 선형 attention의 상태 충돌 반례와 정보량 산술, 증명 상수의 정수 검산을 했습니다. **학습하지 않았고** 사전학습 가중치나 데이터를 쓰지 않았습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(논문에 그림이 없음). 공식 코드는 없습니다.

## 결과 요약

- (L+1)층 구성(복사 1층 + 조회 L층)이 L = 2, 3의 입력 전부(최대 1,048,576개)에서 정답입니다(읽기 오차 3e-17 이하). 복사 층을 빼면 3,328/4,096, 역온도 0.5이면 2,258/4,096만 맞습니다.
- 선형 attention 상태가 작으면(d_k = ceil(log2 n)) n = 4에서 256개 표가 58개 상태로 뭉쳐 같은 상태에서 답이 다른 반례가 나옵니다. d_k = n(원-핫)이면 정확합니다. H = 32, d = 128, p = 16의 선형 층 하나는 8,454,144비트를 나르고 임의 표 조회의 개수 세기 손익분기 길이는 약 45만 토큰입니다.
- 정리 1.1 증명의 상수(보조정리 B.1, 식 12)는 정수로 맞습니다. 틈 둘: 보조정리 B.3의 중간 식이 d(d+1)을 2d로 줄임, 귀납에서 Delta^{2x} 손실이 식 (10)의 계수 4에 안 들어감(계수 5이면 닫힘). 결론은 바뀌지 않습니다.
- 정리가 막는 영역은 선형 층 2^{3L^2}개와 지수적 문맥 길이라 점근 분리로 읽어야 합니다. 정의 2.3은 첫 full 층 앞에 선형 층이 없는 꼴입니다. Qwen3-Next, Qwen3.5, Olmo-Hybrid, Kimi Linear의 config.json 층 패턴은 모두 첫 층이 선형이라 이 정의 밖입니다. 정리 A.9의 증명은 M = n^2이고 정의 2.6은 M = O(n)입니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석과 불일치 I1-I6, 계보와 이후 논문, 증명 검산과 경계 사례, 주장 C1-C11 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 94개 |
| `analysis/run_checks.py`, `results.json` | 열거 결과, 통제 실험, 손익분기 표, 증명 상수 산술 |
| `analysis/hybrid_config_table.py`, `hybrid_config_table_results.json` | 이후 하이브리드 모델 config.json의 층 패턴으로 만든 이론 열 |

## 재실행

```bash
pip install torch numpy pytest
python3 -m pytest analysis/test_minimal_impl.py -q
cd analysis
python3 run_checks.py
```

## 출처와 라이선스

- 논문: arXiv 2602.01763v1, CC BY 4.0, ICML 2026 포스터. 이 노트에는 논문 그림을 넣지 않았습니다(논문에 그림 없음).
- 이 폴더의 구현은 논문의 정의와 식을 보고 직접 짠 것입니다.
