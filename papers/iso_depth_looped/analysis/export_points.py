"""읽은 점을 CSV로 저장한다(그림 3, 5의 마커에서 읽은 값, 논문은 CC BY 4.0). 출력: analysis/points_main_116.csv, points_case_studies.csv"""
import csv, os, sys
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import extract_points as ep, extract_case_points as ec
rows = ep.main()[0]
with open(os.path.join(here, 'points_main_116.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['budget_flops', 'width_s', 'r', 'unique_params_M', 'val_loss_nats_read'])
    for q in sorted(rows, key=lambda q: (q['b'], q['r'], q['s'])): w.writerow([q['C'], q['s'], q['r'], q['N_M'], q['L']])
case = ec.read()
with open(os.path.join(here, 'points_case_studies.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['variant', 'budget_flops', 'width_s', 'r', 'val_loss_nats_read'])
    for k, rr in case.items():
        for q in sorted(rr, key=lambda q: (q['b'], q['r'], q['s'])): w.writerow([k, ep.BUDGETS[q['b']], q['s'], q['r'], q['L']])
print('ok')
