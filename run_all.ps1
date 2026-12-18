# Reproduce every number and the demo from the frozen split (Windows, Python 3.12 venv).
# Needs the private corpus in data/raw (python -m member_b.prepare_local_data).
# runs/final is frozen once its test set has been evaluated (runs/final/TEST_EVALUATED.json):
# the two Member C steps are then skipped and the committed classifiers are used as they are.
$env:PYTHONIOENCODING = "utf-8"
function Invoke-Step([string]$Label, [string[]]$Arguments) {
    Write-Host "== $Label"
    & python @Arguments
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $Label (exit $LASTEXITCODE)"; exit $LASTEXITCODE }
}
Invoke-Step "B: unit and contract tests" @("-m", "pytest", "member_b/tests", "-q")
Invoke-Step "B: logits, features, baseline (about 30 min on CPU)" @("-m", "member_b.run_baseline", "--batch-size", "1", "--device", "cpu")
Invoke-Step "B: output contract on the real corpus" @("-m", "member_b.verify_outputs")
if (Test-Path "runs/final/TEST_EVALUATED.json") {
    Write-Host "== C: runs/final is frozen (test already evaluated once); skipping training and the test run"
} else {
    Invoke-Step "C: selection on validation only" @("-m", "member_c.train_words")
    Invoke-Step "C: the single held-out evaluation" @("-m", "member_c.train_words", "--final-test")
}
Invoke-Step "D: demo == evaluation on every test row, plus latency" @("-m", "member_d.integration_test", "--all", "--latency", "50")
Invoke-Step "D: the demo on http://localhost:7860" @("app.py")
