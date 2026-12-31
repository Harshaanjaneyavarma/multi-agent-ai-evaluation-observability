# Experiment guide

## 1. Reproduce the failure

Open the Experiments page. Leave Offline demo selected and click Run comparison. No model credentials are needed. Each of 20 packets runs through two strategies in alternating order. The baseline recognizes literal words. The candidate recognizes more paraphrases and skips notes and archives. It deliberately deduplicates repeated text so the exercise has a regression.

| Outcome | Cases | Meaning |
| --- | ---: | --- |
| Stayed correct | 12 | Both passed every check |
| Fixed | 7 | Only the candidate passed |
| Regression | 1 | Only the baseline passed |
| Both failed | 0 | Neither passed |

Open Case inspector. P16 contains D1 and D2 with identical referral text and D3 with a plan form. Both strategies produce READY. The candidate reports only D1 and D3. Its evidence precision is 2/2 and recall is 2/3. Identical wording does not prove two documents are interchangeable. In this benchmark, each source must be traceable.

Enter initials and a note under CONFIRM to record agreement with the reference label. DISPUTE records a suspected labeling problem. INVESTIGATE records an unresolved question. The log is append-only through this interface. A note never overwrites evidence or changes a gate. There is no authenticated identity or database tamper protection.

Check Keep duplicate source IDs and run again. The fixture now achieves 20/20. Select the earlier saved experiment to compare traces. This improvement is engineered on known examples. It is useful for testing evaluator behavior, never evidence for a model accuracy claim.

## 2. Understand the graph

The v2 research → writer → reviewer pipeline answers broad questions. Its reviewer can repeat a writer's mistake. The new experiment isolates evidence extraction from deterministic routing so each component can be diagnosed separately.

1. **Extract** receives source documents and instructions. The expected labels stay outside graph state. An offline parser or Ollama produces document/value pairs.
2. **Validate** checks the Pydantic schema and source IDs. One retry includes a concise validation issue. A provider failure goes straight to quarantine. Every extraction attempt, including failed ones, has its own timing and usage record.
3. **Route** gives contradictions priority. Signed plus unsigned or attached plus missing means CONFLICT. Otherwise signed and attached means READY. Remaining packets go to MISSING.
4. **Guard** independently checks READY against an intentionally narrow vocabulary of original document lines. If supporting text is absent or explicitly contradicted the result becomes HOLD. P17 exposes this difference. New wording may require a policy update.
5. **Grade** compares the final route, exact ID set and each extracted value with annotations in datasets/packets.json. An empty expected set and empty valid prediction get full credit. A schema or provider error always fails. Precision uses correct IDs divided by predicted IDs, recall uses correct IDs divided by expected IDs. The dashboard averages these per packet. When there are no expected IDs recall is defined as one for valid predictions. When no IDs are predicted precision is one only if none are expected.

READY is a fictional document-completeness flag. It cannot approve a request, submit a transaction or determine eligibility.

## 3. Interpret the release decision

The candidate must meet the configured pass rate and p95 runtime budget, avoid new failures on previously passing packets and avoid blocked or incorrect READY proposals. Either arm having an execution error holds the comparison. Four-case smoke tests always hold. Incomplete runs are excluded. A pass is a local test outcome only.

The paired metric is a two-sided exact binomial test on cases with different pass outcomes, also called the exact McNemar test. With seven fixes and one regression the illustrative p-value is 2 × (1 + 8) / 256 = 0.0703125. The gate does not use this number. The curated cases share patterns and are too small to support inference about a production population. Add independently annotated, unseen cases before assessing generalization.

Latency uses the nearest-rank 95th percentile across graph executions in each arm. It includes retries, excludes database writes and scoring, and can reflect a cold model start. The benchmark alternates which arm goes first. A single pass cannot measure run-to-run variability. Repeat with fixed models and inputs, then examine individual traces. Missing usage remains null.

## 4. Compare prompts on your Mac

Open Ollama and confirm your model with `ollama list`. From Experiments choose Local Ollama, four packets and the same model for both strategies. Keep the initial candidate instructions for the first run. Inspect JSON spans and source errors in Case inspector. Change one instruction, keep the same model and rerun. Try removing the rule about archived documents on the full set and inspect P19 and P20.

A full run makes 40 extraction requests plus at most one retry per request. Use the four-case option first. Requests are synchronous. If Ollama is unavailable inspect the recorded error and retry after launching the app. Never use the offline demo scores to describe the live model.

For a model-only comparison, put the same prompt in both arms via the Python API below, replacing the second tag with an installed local model. Without matching prompts, model and instruction changes are confounded.

```python
from lab.experiments import Spec, launch
from lab.engine import PROMPTS

data = launch(
    Spec(mode="ollama", candidate="llama3.2:3b", candidate_prompt=PROMPTS["baseline"])
)
print(data["gate"], data["reasons"])
```

## 5. Reproduce from Terminal and Swagger

After the launcher has installed dependencies, open a second terminal.

```bash
.venv/bin/python compare.py
.venv/bin/python compare.py --live --smoke
.venv/bin/python compare.py --live --gate --output comparison.json
bash start.sh test
```

The last full comparison exits with status 2 on HOLD, suitable for a local release check. The GitHub Actions workflow uses offline tests and rebuilds the demo. It requires no live credentials. Rebuild the HTML locally with `.venv/bin/python build_demo.py`. The template is designed for the included trusted fixtures only.

Start Swagger with `bash start.sh api`. Open http://127.0.0.1:8000/docs. POST /experiments with `{"mode":"fixture","repair":false}`. GET /experiments lists recent IDs. GET /experiments/{uid} returns both attempts, source text, settings and decisions. POST /experiments/{uid}/reviews/P16 accepts `{"actor":"HV","label":"CONFIRM","note":"D2 was dropped"}`. Fetch the experiment again to confirm persistence.

## 6. Source map and limits

| File | Responsibility |
| --- | --- |
| lab/engine.py | Structured extraction, bounded retries, routing and evidence checks |
| lab/experiments.py | Pairing, fingerprints, gate, p95 and exact paired comparison |
| lab/store.py | SQLite experiments, attempts and reviewer notes |
| pages/1_Experiments.py | Streamlit dashboard, drill-down and export |
| tests/test_lab.py | Offline, mocked provider, UI and API regression tests |
| datasets/packets.json | 20 synthetic fixtures and answer keys |

The fingerprint records source, packet content, prompt text and model tags. A local model tag can be replaced. Record its digest separately for strict reproducibility. The benchmark is fixed to the included 20 cases. When extending it, update Spec.size, smoke selection, full-size gate, UI controls and expected test values together. A true deployment would also need authorization, a secure data boundary, independent annotations, representative held-out batches and job recovery. Optional DeepEval and Langfuse hooks described in README belong to the article workflow. The packet lab uses its own local evaluator and spans.
