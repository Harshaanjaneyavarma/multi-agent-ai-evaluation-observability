# Walkthrough for interviews

**How does your system work?**

I built a local Python workflow with three roles using LangGraph and Ollama. The researcher generates notes, the writer drafts an article and the reviewer returns structured scores. I validate the JSON with Pydantic and use Python to calculate the verdict. The three roles use the same underlying model, so they can share errors.

**How do you diagnose slow or failed runs?**

I look up the trace ID in SQLite, then compare model call durations, token usage and error types. I separate execution status from quality. A workflow can finish successfully and still return NEEDS REVIEW. If a reviewer response fails validation, I allow one retry and include the extra tokens.

**What was a specific issue?**

My reviewer repeated prose and gave contradictory scores. I replaced text parsing with a schema and kept the scoring rule deterministic. That fixes the output contract. I would calibrate factual quality against expert-labeled cases before making any accuracy claim.

**Demo**

1. Run a dataset case in the dashboard and explain the expected terms.
2. Show the individual model calls and how the risks reduce the score.
3. Submit a second question through Swagger. Refresh the dashboard and compare results.
4. Run the tests to demonstrate malformed JSON recovery and a simulated connection failure. Distinguish local tests from live integrations.

## Discussing the paired experiment

**Why was the higher score held?**

In my synthetic test harness, the candidate fixed seven cases but failed a packet that previously passed. The two referral documents had identical text. Deduplication removed a source ID while leaving the final route unchanged. By evaluating source recall and extracted values independently, I could detect the loss, preserve the original trace and rerun with source-aware handling.

**What did you actually measure?**

The initial 13/20 and 19/20 results came from deterministic test fixtures. The repaired fixture scored 20/20 on the same designed cases. I would report live Ollama results separately, and I would use unseen examples and independent reviewers before making performance claims.

**Why use deterministic routing?**

The model handles variation in document language. Code handles explicit contradiction and completeness rules. I can change the extraction prompt and inspect whether a mistake originated in the evidence, the routing rule or the final check.
