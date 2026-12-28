#!/usr/bin/env python3
"""Prompt development check on saved A/B tasks (results only logged; checkpoint unchanged)."""
import json, sys, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "/home/intern/Uzbek_Corpus_V2_Improvement/scripts")
import v2_recover as V, v2_model as M, v2_common as C, v2_prompts as P
V._init()
c = V._PC
per = int(sys.argv[1]) if len(sys.argv) > 1 else 3
tasks = []
for k in V.PRIORITY:
    tasks += c.execute("SELECT t.task_id,t.row_index,t.kind,t.pdf,t.page,t.para FROM prompt_ab a JOIN model_tasks t USING(task_id) "
                       "WHERE a.kind=? ORDER BY a.old_verdict='accepted' DESC, a.task_id LIMIT ?", (k, per)).fetchall()
specs = [s for _, s, _ in map(V._prep, tasks) if s]
out = open(C.W / "model_outputs" / "prompt_dev.jsonl", "a", encoding="utf-8")
res_c, tok = {}, Counter()
with ThreadPoolExecutor(8) as ex:
    for sp, res in zip(specs, ex.map(M.run_task2, specs)):
        k = res_c.setdefault(sp["kind"], Counter())
        k[res.get("verdict")] += 1
        tok[sp["kind"]] += sum((a.get("prompt_tokens") or 0) + (a.get("completion_tokens") or 0) for a in res["attempts"])
        out.write(json.dumps({"prompt": P.PROMPT_VERSION, "task_id": sp["task_id"], **res}, ensure_ascii=False) + "\n")
for k, v in res_c.items():
    print(k, dict(v), tok[k])
