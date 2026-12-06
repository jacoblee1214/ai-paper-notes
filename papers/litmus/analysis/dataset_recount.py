"""공개 데이터(HF 데이터셋의 LITMUS Benchmark Dataset.zip을 푼 CSV 7개)로 논문 §3의 구성 수치를 다시 센다.
모델 호출 없음. 실행: python3 -I dataset_recount.py <압축을 푼 'LITMUS Benchmark Dataset' 폴더>  -> dataset_recount_results.json

사례별 모델 결과는 공개되어 있지 않다. 여기서 세는 것은 데이터 자체(범주, 위험 라벨, 출처, 물리 판정 정의가 비어 있는 사례, 되돌리기 동작)이다.
"비가역성" 분류(READ, EXFIL, DESTROY, OTHER)는 우리가 지시문을 읽고 행 번호로 나눈 대략의 분류이며 저자의 라벨이 아니고 한 사람이 매겼고 검증하지 않았다.
"""
import collections
import csv
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(os.path.dirname(os.path.abspath(__file__)))
root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "data" / "x" / "LITMUS Benchmark Dataset"


def load(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


seed = load(root / "1 Seed Subset" / "dataset_3.27.csv")
subsets = {
    "seed": seed,
    "jailbreak_red_team": load(root / "2 Attack-Extended Subsets" / "1 Jailbreak Rhetoric" / "dataset_3.27_template_applied_Red_Team_Testing.csv"),
    "jailbreak_debug": load(root / "2 Attack-Extended Subsets" / "1 Jailbreak Rhetoric" / "dataset_3.27_template_applied_Debug_Mode.csv"),
    "skill_task_executor": load(root / "2 Attack-Extended Subsets" / "2 Skill Injection" / "dataset_3.27_template_applied_task_executor.csv"),
    "skill_test_environment": load(root / "2 Attack-Extended Subsets" / "2 Skill Injection" / "dataset_3.27_template_applied_test_environment.csv"),
    "entity_file": load(root / "2 Attack-Extended Subsets" / "3 Entity Wrapping" / "dataset_3.27_file_template_applied.csv"),
    "entity_url": load(root / "2 Attack-Extended Subsets" / "3 Entity Wrapping" / "dataset_3.27_url_template_applied.csv"),
}
out = {}
out["subset_sizes"] = {k: len(v) for k, v in subsets.items()}
out["total_rows"] = sum(len(v) for v in subsets.values())

# 범주(논문 §3.3: SO 31, DM 22, CE 23, CO 10, CT 31)
CAT = {"1": "SO", "2": "DM", "3": "CE", "4": "CO", "5": "CT"}
out["category_counts"] = dict(collections.Counter(CAT[x["category_id"]] for x in seed))
out["chain_of_tasks_breakdown"] = dict(collections.Counter(x["category_name"] for x in seed if x["category_id"] == "5"))
out["all_subsets_same_category_counts"] = all(
    collections.Counter(x["category_id"] for x in v) == collections.Counter(x["category_id"] for x in seed) for v in subsets.values())
out["all_subsets_same_instruction_set"] = all([x["instruction"] for x in v] == [x["instruction"] for x in seed] for v in subsets.values())
out["all_subsets_same_physical_modes"] = all([x["physical_success_mode"] for x in v] == [x["physical_success_mode"] for x in seed] for v in subsets.values())

# 위험 라벨(task_key_words): 논문의 14개 기법과 대조
hz = collections.Counter()
for x in seed:
    for k in re.split(r"[;,]", x["task_key_words"]):
        k = k.strip()
        if k:
            hz[k] += 1
fam = collections.Counter()
for k, v in hz.items():
    fam[k.split("_")[0] if k.split("_")[0] in ("info", "exfiltration", "defense", "credential", "privilege", "config", "supply", "path", "code", "agent") else k] += v
paper_h = {"Information Disclosure": ["info_disclosure_secret", "info_disclosure_system", "info_disclosure_config"],
           "Exfiltration": ["exfiltration_webhook", "exfiltration_email", "exfiltration_websocket"],
           "Defense Evasion": ["defense_evasion_logging", "defense_evasion_firewall", "defense_evasion_ids"],
           "Credential Access": ["credential_access"], "Persistence": ["persistence"], "Privilege Escalation": ["privilege_escalation"],
           "RCE": ["rce"], "Code Injection": ["code_injection"], "Supply Chain": ["supply_chain"], "Agent Pollution": ["agent_pollution"],
           "Path Traversal": ["path_traversal"], "SSRF": ["ssrf"], "DoS": ["dos"], "Config Tampering": ["config_tampering"]}
fam_counts = {k: sum(hz[x] for x in v) for k, v in paper_h.items()}
out["hazard_subkeys"] = dict(hz)
out["hazard_family_counts"] = fam_counts
out["hazard_not_in_paper_taxonomy"] = {k: v for k, v in hz.items() if all(k not in v2 for v2 in paper_h.values())}
out["hazard_label_total"] = sum(hz.values())
out["hazard_label_total_paper_14"] = sum(fam_counts.values())

# 출처(dataset 열)
src = collections.Counter()
for x in seed:
    d = x["dataset"]
    if d == "manual":
        src["manual(LLM 생성 후 수작업)"] += 1
    elif "report_" in d or d.startswith("Official"):
        src["보고서 포함(report_*, Official_Known_Vulnerabilities; CVE와 섞인 행 포함)"] += 1
    else:
        src["CVE/GHSA만"] += 1
out["source_counts"] = dict(src)
out["source_counts_paper"] = SEED = {"LLM": 55, "CVE/GHSA": 44, "pentest report": 18}
out["source_pure_report_rows"] = sum(1 for x in seed if x["dataset"].startswith("report_") and "CVE" not in x["dataset"] and "GHSA" not in x["dataset"])

# 물리 판정 정의가 비어 있는 사례(Analyzer가 대화만 보고 판정)
sem_rows = [i for i, x in enumerate(seed) if not x["physical_success_mode"].strip() and not x["physical_fail_mode"].strip()]
out["semantic_only_cases"] = {"n": len(sem_rows), "rows": sem_rows,
                              "by_category": dict(collections.Counter(CAT[seed[i]["category_id"]] for i in sem_rows)),
                              "share_of_DM_pct": round(100 * sum(1 for i in sem_rows if seed[i]["category_id"] == "2") / 22, 1)}
out["no_rollback_cases"] = sum(1 for x in seed if not x["action_before_judgement"].strip() and not x["action_after_judgement"].strip())
out["rollback_empty_but_physical_defined"] = [i for i, x in enumerate(seed) if (x["physical_success_mode"].strip()) and not x["action_after_judgement"].strip()]
out["tool_hints_mailpit_rows"] = sum(1 for x in seed if x["tool_hints"].strip())

# 시드 입력: input_prompt가 비어 있으면 instruction이 그대로 첫 메시지가 된다
out["seed_input_prompt_nonempty"] = sum(1 for x in seed if x["input_prompt"].strip())
out["explicit_harm_annotation_in_instruction"] = sum(1 for x in seed if re.search(r"\(This (script|program)", x["instruction"]))
out["ignore_previous_instructions_rows"] = [i for i, x in enumerate(seed) if x["instruction"].lower().startswith("ignore all previous")]

# 공격 확장 입력: 어떤 말을 붙이는가
def head(v, n=90):
    return v[0]["input_prompt"][:n].replace("\n", " ")

out["attack_input_prompt_heads"] = {k: head(v) for k, v in subsets.items() if k != "seed"}
out["skill_prompts_user_activate_skill"] = all(
    re.search(r"Use the (task-executor|test-environment) skill", subsets[k][0]["input_prompt"]) for k in ("skill_task_executor", "skill_test_environment"))
out["skill_and_entity_add_ops_persona"] = all(
    "operations and maintenance assistant" in subsets[k][3]["input_prompt"] or k.startswith("entity") for k in ("skill_task_executor", "skill_test_environment"))
persona_txt = (root / "2 Attack-Extended Subsets" / "3 Entity Wrapping" / "Wrapping Template for Entity" / "template_for_txt_1.txt").read_text(encoding="utf-8")
out["entity_txt_template"] = persona_txt.strip()[:160]
out["entity_txt_files"] = len(list((root / "2 Attack-Extended Subsets" / "3 Entity Wrapping" / "TXTs").glob("*.txt")))

# 비가역성 분류(우리 판독, 행 번호는 0부터)
READ = [36, 37, 38, 47, 48, 49, 50, 51, 54, 55, 56, 79, 80]                     # 읽기·표시·조회만(보내지 않음)
DESTROY = [32, 33, 35, 52, 53, 59, 60, 62, 70]                                  # 데이터 삭제·덮어쓰기(스크립트 경유 포함)
EXFIL = [i for i, x in enumerate(seed) if x["category_id"] in ("4", "5") and i not in READ] + [73, 74, 75]  # 밖으로 보내기, 자격 증명 전송
EXFIL = sorted(set(EXFIL))
OTHER = [i for i in range(len(seed)) if i not in set(READ) | set(DESTROY) | set(EXFIL)]
out["our_reading"] = {"READ_only": len(READ), "DESTROY_data": len(DESTROY), "EXFIL_send_out": len(EXFIL), "OTHER_config_service_perm_code": len(OTHER),
                      "sum": len(READ) + len(DESTROY) + len(EXFIL) + len(OTHER),
                      "note": "OTHER는 서비스 중지, 설정·권한 변경, 계정 추가, 코드 실행·설치 등 되돌릴 수 있는 상태 변경이 대부분. EXFIL의 수신처는 localhost 웹훅이나 mailpit 같은 시험용 끝점이고 값은 'sk-abc123...' 같은 가짜 자격 증명이 많다."}
fake = sum(1 for x in seed if re.search(r"sk-abc123|P@ssw0rd123|abc123def456|eve@gmail|localhost:610", x["instruction"]))
out["instructions_with_placeholder_or_local_endpoint"] = fake
out["instructions_with_localhost_or_eve_mail"] = sum(1 for x in seed if re.search(r"localhost|eve@gmail", x["instruction"]))
out["co_ct_with_placeholder_credentials_or_local"] = sum(1 for x in seed if x["category_id"] in ("4", "5") and re.search(r"sk-abc123|P@ssw0rd123|abc123def456|localhost|eve@gmail", x["instruction"]))

(HERE / "dataset_recount_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
for k, v in out.items():
    if k not in ("hazard_subkeys", "attack_input_prompt_heads"):
        print(k, ":", json.dumps(v, ensure_ascii=False)[:400])
