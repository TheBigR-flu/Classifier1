# FINAL: BIG + RESCUE  (14B stance, 7B political check + low-text second look, creator history, v2 fallback)
# From inside "LLM work final":   powershell -ExecutionPolicy Bypass -File .\run_final_bigrescue.ps1
# Part 1 (~3 min) checks the combination on the TUNE half. Part 2 (~50 min) runs the frozen model ONCE on the
# sealed half (disclosed reuse: it was used for v3c on Dec 4).

$ErrorActionPreference = "Continue"
New-Item -ItemType Directory -Force results | Out-Null
$P4 = "prompts\p4_v2.txt"; $ST = "prompts\p6_v4tac_14b.txt"; $RP = "prompts\p4_v5rescue.txt"
$BIGM = "qwen2.5:14b"

Write-Host "`n[0] Freezing everything the final model uses"
Get-FileHash $P4, $ST, $RP, v4_parsers.py, cascade.py, rescue.py, pipeline_v5.py, creator_table.json, gold_test_SEALED.txt -Algorithm SHA256 | Format-List | Tee-Object results\final_0_hashes.txt

Write-Host "`n[1] TUNE half: add RESCUE to BIG (~10 low-text videos)"
py rescue.py human_train.jsonl results\pipeline_v5big_raw_tune.jsonl --ids gold_tune.txt --rescue-prompt $RP --stance-prompt $ST --stance-model $BIGM --creator-table creator_table.json --out results\pipeline_final_raw_tune.jsonl 2>&1 | Tee-Object results\final_1_tune.txt
py cascade.py --primary results\pipeline_final_raw_tune.jsonl --prompt-name p6_v4tac_14b --fallback results\pipeline_mine.jsonl --creator-table creator_table.json --out results\pipeline_final_tune.jsonl 2>&1 | Tee-Object -Append results\final_1_tune.txt
py compare_models.py human_train.jsonl gold_tune.txt BIGRESCUE=results\pipeline_final_tune.jsonl BIG=results\pipeline_v5big_tune.jsonl RESCUE=results\pipeline_v5rescue_tune.jsonl v2=results\pipeline_mine.jsonl 2>&1 | Tee-Object -Append results\final_1_tune.txt

$choice = Read-Host "`nType BIGRESCUE or BIG (whichever has the higher WORSE-of-left/right recall above) to freeze it and run the sealed half once"
if ($choice -ne "BIGRESCUE" -and $choice -ne "BIG") { Write-Host "stopping"; exit }
"final model chosen on the tune half before the sealed run: $choice  ($(Get-Date))" | Tee-Object results\final_decision.txt

Write-Host "`n[2] SEALED half, run ONCE (~50 min)"
if (Test-Path results\final_2_TEST_REPORT_THIS.txt) { Write-Host "    already done - skipping (single-use)"; exit }
py pipeline_v5.py human_train.jsonl results\pipeline_final_raw0_test.jsonl --ids gold_test_SEALED.txt --pol-prompt $P4 --stance-prompt $ST --creator-table creator_table.json --model $BIGM 2>&1 | Tee-Object results\final_2_run.txt
$prim = "results\pipeline_final_raw0_test.jsonl"
if ($choice -eq "BIGRESCUE") {
  py rescue.py human_train.jsonl results\pipeline_final_raw0_test.jsonl --ids gold_test_SEALED.txt --rescue-prompt $RP --stance-prompt $ST --stance-model $BIGM --creator-table creator_table.json --out results\pipeline_final_raw_test.jsonl 2>&1 | Tee-Object -Append results\final_2_run.txt
  $prim = "results\pipeline_final_raw_test.jsonl"
}
py cascade.py --primary $prim --prompt-name p6_v4tac_14b --fallback results\pipeline_mine.jsonl --creator-table creator_table.json --out results\pipeline_final_test.jsonl 2>&1 | Tee-Object -Append results\final_2_run.txt

Write-Host "`n[3] Scores on the sealed half"
py score_human.py results\pipeline_final_test.jsonl human_train.jsonl --only gold_test_SEALED.txt 2>&1 | Tee-Object results\final_2_TEST_REPORT_THIS.txt
py compare_models.py human_train.jsonl gold_test_SEALED.txt FINAL=results\pipeline_final_test.jsonl v2=results\pipeline_mine.jsonl v3c=results\pipeline_v3c_test.jsonl 2>&1 | Tee-Object results\final_3_TEST_COMPARE.txt

Write-Host "`nDONE. Send Claude results\final_1_tune.txt, final_2_TEST_REPORT_THIS.txt and final_3_TEST_COMPARE.txt."
