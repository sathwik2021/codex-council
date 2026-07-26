# Codex Council

A multi-agent LLM code-review pipeline that routes questions about a codebase to specialist teams (Security, Architecture, Bug Hunting, Optimization, Time Complexity, Generalist), each running a **Generator → Critic → Verifier** debate loop, mediated across teams, and synthesized into a single actionable report.

Built on a mix of local models (via Ollama) and API models (Groq, Gemini, Mistral, OpenRouter, Z.AI), with automatic key rotation and provider fallback.

---

## Setup

### 1. Clone and install Python dependencies
```bash
git clone https://github.com/sathwik2021/codex-council.git
cd codex-council
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

### 2. Install Ollama and pull the required local models
Install [Ollama](https://ollama.com) first, then pull each model used by the pipeline:
```bash
ollama pull qwen2.5:7b
ollama pull deepseek-coder:6.7b
ollama pull qwen3:8b
ollama pull phi4-mini
ollama pull nomic-embed-text
```
Make sure `ollama serve` is running before you run the pipeline.

### 3. Add your API keys
Open `codex_council_config.yaml` and fill in keys for whichever providers you want to use, under `api_keys:`. You can add multiple keys per provider — the pipeline rotates through them automatically.

**Note:** every specialist team is `enabled: true` by default in the committed config. If you don't have keys for a given team's assigned API provider, that team will fall back to another provider (if configured) or fail gracefully for that team only — the rest of the pipeline still completes. To avoid needing every provider's keys at once, either fund the providers currently assigned in the config, or edit `codex_council_config.yaml` to reassign teams to providers you do have keys for, or set unused teams to `enabled: false`.

### 4. Run it
```bash
python phases/phase5_synthesizer.py "<project_path>" "<your question>"
```
Quote the project path if it contains spaces. Example:
```bash
python phases/phase5_synthesizer.py "C:\Users\you\my-project" "review the auth flow for security issues"
```

Reports and session data are saved to `./codex_output/` (created automatically on first run).

---

## How it works

```
Phase 0: Indexer      — chunk + embed the target codebase (BM25 + vector search)
Phase 1: Planner       — classify the question, route to 1–3 specialist teams
Phase 2: Retrieval     — pull the most relevant code chunks per team
Phase 3: Specialist Teams — Generator (prose) → Extractor (structured claims)
                            → Critic (adversarial challenge) → Verifier (evidence packages)
Phase 3.5: Cross-Team Discussion — teams react to each other's findings
Phase 4: Mediator      — detect and resolve conflicts between teams
Phase 5: Answer Writer + State Compressor — final markdown report
```

---

## Specialist Teams

| Team | Role |
|---|---|
| `security` | SQL injection, XSS, auth flaws, exposed secrets, insecure dependencies |
| `architect` | Coupling, SOLID violations, separation of concerns, god objects |
| `optimizer` | Bottlenecks, caching, blocking I/O, memory leaks |
| `bug_hunter` | Logic errors, off-by-one, unhandled exceptions, null derefs |
| `time_complexity` | Big-O analysis, N+1 patterns, missing memoization, quadratic loops |
| `generalist` | Broad forward-looking assessment when no single domain dominates |

Each team can independently enable/disable, and assign different models to its Generator / Critic / Verifier roles via `codex_council_config.yaml`.

---

## Provider infrastructure

- **Local (free, no API cost):** Ollama — `qwen2.5:7b` (planner/extractor), `deepseek-coder:6.7b`, `qwen3:8b`, `phi4-mini`, `nomic-embed-text` (embeddings)
- **API (with automatic key rotation + provider fallback):** Groq, Gemini, Mistral, DeepSeek, OpenRouter, Z.AI (GLM), Fireworks

Key rotation logic: on a `429`/`401`/`402`/`403`, immediately rotates to the next untried key for the same provider — no artificial sleep-then-retry. Only once every key for a provider is exhausted does it fall back to the next provider in the chain (`groq → openrouter`, `gemini → groq → mistral → openrouter`, etc.), and multi-hop fallback (skipping a provider with zero keys to reach the next one) is confirmed working.

---

## Known bugs found and fixed during development

This project went through an extended, evidence-driven debugging process. Notable fixes:

- **JSON-escaping in Verifier output** — LLM-generated evidence packages routinely embedded raw multiline code (docstrings, backticks, nested triple-quotes) inside JSON string fields. Went through three iterations: a non-greedy regex that missed nested delimiters, an overly-greedy fix that silently merged multiple findings into one field (caught via always-on raw-output logging), and a final version anchored on the schema's next known field name.
- **Refusal / identity-confusion detection** — small local models occasionally produced degenerate output ("I am an AI developed by...") instead of real analysis. Fixed with a marker-based first-pass check plus a semantic LLM-classifier fallback for novel phrasing the markers missed.
- **Key rotation logic** — original implementation had a fixed 3-retry cap regardless of how many keys were configured, and no fallback path at all on `401`/`403`/`402` errors. Rewritten to rotate through every available key before falling back to the next provider.
- **Provider name collision in the planner** — `phase1_planner.py` referred to the time-complexity team as `"complexity"` in some places and `"time_complexity"` in others (four separate locations), silently deactivating that team on every run regardless of the LLM's actual output.
- **Cerebras integration** — replaced with Z.AI (GLM) after confirming (via raw `curl`, not just app-level testing) that the `wrong_api_key` failure was a genuine account-level issue, not a code bug.
- **Z.AI thinking-mode bug** — GLM's reasoning mode was consuming the entire token budget on internal chain-of-thought, leaving the actual `content` field empty. Fixed by explicitly disabling thinking mode and adding a fallback read of `reasoning_content`.
- **Embedding throughput** — batch size tuned from 50 → 300 based on real timing tests against realistic (not toy) chunk sizes; combined with excluding non-source files (TensorBoard logs, etc.) from chunking, reduced indexing time on a real project from ~150,000 chunks to ~7,500.

---

## Known limitations (honestly documented, not hidden)

- **Simultaneous team activation caps around 2 in practice.** The system supports up to 3 concurrent teams by design, but the local planner model (`qwen2.5:7b`) rarely scores three domains above the 50% activation threshold at once, even when explicitly asked to. Not a bug — a calibration ceiling of the current planner model.
- **Session continuation / resume is implemented but unreachable.** `phase1_planner.py` accepts a `session_state` parameter and has logic to inject prior-session context into the prompt, but the CLI entry point (`phase5_synthesizer.py`) never constructs or passes one. The feature exists in the codebase but has no way to be triggered today.
- **Free-tier API models are volatile.** Several providers used during testing (OpenRouter free-tier, Z.AI) explicitly document these as temporary/subject to change without notice. Don't assume today's model roster is permanent.

---

## Configuration reference

All models, API keys, and team settings live in `codex_council_config.yaml`. Key sections:
- `api_keys` — one list per provider, add as many keys as you want
- `available_models` — model registry per provider, add new models here before assigning them to roles
- `security` / `architect` / `optimizer` / `bug_hunter` / `generalist` / `time_complexity` — per-team `enabled` flag and `generator`/`critic`/`verifier` model assignments
- `retrieval`, `debate`, `output`, `tools` — runtime tuning (chunk retrieval count, debate rounds, output paths, linter integration)

See inline comments in the file for the full schema.
