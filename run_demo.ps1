# DEMO: the frozen final model (BIG + RESCUE) on 200 random UNCODED videos from your own feed.
# From inside "LLM work final":   powershell -ExecutionPolicy Bypass -File .\run_demo.ps1      (~25-35 min)
# Shows the model in action. These videos are not hand-coded, so this is not an accuracy test.

$ErrorActionPreference = "Continue"
New-Item -ItemType Directory -Force results | Out-Null
$P4 = "prompts\p4_v2.txt"; $ST = "prompts\p6_v4tac_14b.txt"; $RP = "prompts\p4_v5rescue.txt"; $BIGM = "qwen2.5:14b"

Write-Host "`n[1] Political check (7B) + v2 stance for the fallback step"
py pipeline_v5.py demo_200.jsonl results\demo_v2.jsonl --pol-prompt $P4 --stance-prompt prompts\p6_v2.txt --stance-num-ctx 2048 2>&1 | Tee-Object results\demo_run.txt

Write-Host "`n[2] 14B stance with creator history"
py pipeline_v5.py demo_200.jsonl results\demo_raw0.jsonl --pol-prompt $P4 --stance-prompt $ST --creator-table creator_table.json --model $BIGM 2>&1 | Tee-Object -Append results\demo_run.txt

Write-Host "`n[3] RESCUE second look at low-text rejects, then creator history / v2 fallback"
py rescue.py demo_200.jsonl results\demo_raw0.jsonl --rescue-prompt $RP --stance-prompt $ST --stance-model $BIGM --creator-table creator_table.json --out results\demo_raw.jsonl 2>&1 | Tee-Object -Append results\demo_run.txt
py cascade.py --primary results\demo_raw.jsonl --prompt-name p6_v4tac_14b --fallback results\demo_v2.jsonl --creator-table creator_table.json --texts demo_200.jsonl --out results\demo_final.jsonl 2>&1 | Tee-Object -Append results\demo_run.txt

Write-Host "`n[4] Results"
py demo_view.py demo_200.jsonl results\demo_final.jsonl 2>&1 | Tee-Object results\demo_SUMMARY.txt
