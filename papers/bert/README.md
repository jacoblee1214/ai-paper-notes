# BERT (arXiv:1810.04805) 분석 노트

Devlin 외(NAACL 2019)의 BERT를 구현 모드로 검토한 노트입니다. 작은 BERT(임베딩 = 토큰 + 위치 + 세그먼트, Post-LN 인코더, tanh 풀러, 임베딩 가중치를 공유하는 MLM 헤드, NSP 헤드)와 MLM 마스킹 절차를 PyTorch로 짜서(CPU, 학습 없음, pytest 25개) 마스킹 비율, 어텐션 마스크, 파라미터 수와 FLOPs를 검산하고 원문 표 1, 5, 6, 8을 평가 세트 크기로 다시 계산했습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC BY가 아니라 비독점 배포 라이선스라서). 공식 코드(google-research/bert, Apache-2.0)는 정적으로 읽기만 했고 포함하지 않았습니다.

## 결과 요약

- 15% 선택의 실제 입력 손상률은 13.5%이고, 보이는 토큰 중 3.41%가 예측 대상, 1.70%가 무작위로 바뀐 토큰입니다. 공개 코드는 독립 선택이 아니라 정확한 개수 선택입니다(길이 128에서 항상 19개).
- 표 1의 Average는 MNLI m, mm를 별개로 센 9개 숫자의 산술평균입니다. BERT-Base가 GPT보다 낫다는 결론은 9개 숫자 모두 z >= 2.0이지만 Large 대 Base는 STS-B와 MRPC에서 표본 오차 안입니다.
- 절제 표 5에서 NSP 제거의 손해는 QNLI만 표본 오차 위이고(z = 5.4), 표 8의 MNLI 차이는 전부 표본 오차 안(|z| <= 1.1)입니다.
- 파라미터 수: Base 110,106,428, Large 336,226,108(논문의 340M은 올림). 부록의 "약 40 에폭"은 길이 128/512 혼합과 맞지 않습니다(12.9 에폭 이하).
- 공개 코드의 옵티마이저는 편향 보정이 없고 분리형 weight decay, eps = 1e-6, 기울기 클리핑 1.0입니다(논문은 Adam + L2 weight decay).

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 식 검산과 수치, 이후 문헌 C1-C14와 코드 대조 D1-D9 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 25개 |
| `analysis/run_checks.py`, `results.json` | 수치 확인 스크립트와 결과 |

## 재실행

```bash
pip install torch pytest numpy
python3 -m pytest analysis -q
cd analysis
python3 run_checks.py
```

## 출처와 라이선스

- 논문: arXiv 1810.04805v2, arXiv 비독점 배포 라이선스. 논문 그림은 넣지 않았습니다.
- 이 폴더의 구현은 논문의 식과 공개 코드를 읽고 직접 짰습니다.
