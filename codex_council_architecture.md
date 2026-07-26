# CODEX COUNCIL — FINAL ARCHITECTURE
> Consolidated from: original design + 7 AI critiques (Claude, ChatGPT o3, Gemini 2.5 Pro, DeepSeek R1, + 3 others)
> Last updated: 2026-06-28

---

## CORE PRINCIPLES
- Ollama = sequential only (6GB VRAM, one model at a time)
- API models = parallel via OllamaQueue scheduler
- 70MB+ codebases supported via retrieval-first (never raw injection)
- Every API call has key rotation + provider fallback
- All teams/models chosen via config file
- Confidence scores computed algorithmically, not model-generated
- Run as: `python codex_council.py --path ./project --question "..."`
- Optional: `--dry-run` to validate config before spending tokens
- Optional: `--continue session_id` for follow-up questions
- Optional: `--fast` skips all Verifiers for quick first pass

---

## FILE STRUCTURE
```
codex_council/
├── codex_council.py            # entry point, CLI args
├── codex_council_config.yaml   # user config (models, keys, teams)
├── core/
│   ├── config_loader.py        # reads + validates config, checks model registry
│   ├── api_router.py           # key rotation, fallback chain, rate limits, concurrency cap
│   ├── ollama_manager.py       # OllamaQueue: sequential load/unload, VRAM management
│   ├── streaming.py            # terminal streaming strategy (buffered, not raw parallel)
│   ├── claim_registry.py       # stable Claim IDs, deduplication across teams
│   └── confidence_scorer.py    # algorithmic confidence from evidence, not model-generated
├── phases/
│   ├── phase0_indexer.py       # deterministic indexing, ChromaDB, caching, linter pre-run
│   ├── phase1_planner.py       # compressed snapshot → question classification → team routing
│   ├── phase2_retrieval.py     # hybrid retrieval, confidence gating, token budgeting per model
│   ├── phase3_teams.py         # OllamaQueue scheduling, G→C→V loops, missing_context pass
│   ├── phase4_mediator.py      # conflict extraction, gap-filler retrieval, targeted re-eval
│   └── phase5_synthesizer.py   # answer writer + state compressor (separate jobs)
├── tools/
│   ├── ast_parser.py           # tree-sitter AST extraction (static only, documented limitation)
│   ├── grep_tool.py            # subprocess grep/ripgrep, pre-run and inject results
│   ├── bm25_index.py           # keyword search
│   ├── file_filter.py          # gitignore parser, binary filter
│   ├── linter_runner.py        # ruff, bandit, mypy — runs during indexing, cached
│   └── sandbox_executor.py     # OPTIONAL, disabled by default, Docker only
├── knowledge/
│   └── repo_knowledge_base.py  # persistent repo memory across sessions
└── codex_output/               # all reports + session JSONs saved here
    ├── index/                  # ChromaDB + BM25 per project (keyed by project hash)
    ├── reports/                # markdown reports
    └── sessions/               # session JSON files
```

---

## CONFIG FILE
```yaml
# codex_council_config.yaml

# ── API KEYS (unlimited per provider) ─────────────────────
api_keys:
  gemini:
    - "AIza..."
    - "AIza..."         # add as many as you want
  groq:
    - "gsk_..."
    - "gsk_..."
  mistral:
    - "..."
  deepseek:
    - "..."
    - "..."
  openrouter:
    - "..."
  cerebras:
    - "..."
  fireworks:
    - "..."
  nvidia_nim:
    - "..."

# ── AVAILABLE MODEL REGISTRY ──────────────────────────────
# context_window in tokens — used for retrieval budgeting
available_models:
  ollama:
    - name: qwen2.5:7b
      context_window: 32000
    - name: qwen3:8b
      context_window: 32000
    - name: deepseek-coder:6.7b
      context_window: 16000
    - name: deepseek-r1:7b
      context_window: 32000
    - name: phi-4-mini
      context_window: 16000
    - name: gemma3:12b
      context_window: 32000
    - name: mistral:7b
      context_window: 32000
    - name: llama3.2:3b
      context_window: 8000
    - name: llama3.1:8b
      context_window: 32000
    - name: nomic-embed-text
      context_window: 8192    # embeddings only

  gemini:
    - name: gemini-2.0-flash
      context_window: 1000000
    - name: gemini-1.5-pro
      context_window: 2000000
    - name: gemini-2.5-pro
      context_window: 2000000

  groq:
    - name: llama-3.3-70b-versatile
      context_window: 128000
    - name: llama-3.1-8b-instant
      context_window: 128000
    - name: mixtral-8x7b-32768
      context_window: 32768
    - name: gemma2-9b-it
      context_window: 8192

  mistral:
    - name: mistral-large-latest
      context_window: 128000
    - name: mistral-small-latest
      context_window: 32000
    - name: codestral-latest
      context_window: 32000

  deepseek:
    - name: deepseek-chat
      context_window: 64000
    - name: deepseek-coder
      context_window: 64000
    - name: deepseek-r1
      context_window: 64000

  openrouter:
    - name: meta-llama/llama-3.3-70b-instruct
      context_window: 128000
    - name: qwen/qwen-2.5-72b-instruct
      context_window: 128000
    - name: google/gemini-2.0-flash-exp
      context_window: 1000000

  cerebras:
    - name: llama-3.3-70b
      context_window: 128000
    - name: llama3.1-8b
      context_window: 8192

  fireworks:
    - name: accounts/fireworks/models/llama-v3p3-70b-instruct
      context_window: 128000
    - name: accounts/fireworks/models/deepseek-coder-v2-lite-instruct
      context_window: 32000

# ── ORCHESTRATION AGENTS (always run) ─────────────────────
planner:
  model: qwen2.5:7b           # local, sequential, small + fast

mediator:
  model: gemini-2.0-flash     # large context, handles all evidence packages

answer_writer:
  model: mistral-large-latest # produces markdown report

state_compressor:
  model: qwen2.5:7b           # separate job from answer writer, local + cheap

# ── SPECIALIST TEAMS ──────────────────────────────────────
# enabled: false = team skipped entirely
# blank verifier = G→C only, skip verification step
# Generator context budget = 60% of model's context_window

security:
  enabled: true
  generator: deepseek-coder:6.7b    # ollama
  critic: llama-3.3-70b-versatile   # groq
  verifier: gemini-2.0-flash        # gemini

architect:
  enabled: true
  generator: gemini-2.0-flash       # gemini
  critic: mistral-large-latest      # mistral
  verifier: qwen3:8b                # ollama

optimizer:
  enabled: false

bug_hunter:
  enabled: true
  generator: deepseek-coder:6.7b    # ollama
  critic: gemini-2.0-flash          # gemini
  verifier:                         # blank = no verifier

generalist:
  enabled: false                    # enable for advisory/forward-looking questions

# ── RUNTIME SETTINGS ──────────────────────────────────────
retrieval:
  embedding_model: nomic-embed-text
  top_k: 15
  confidence_threshold: 0.45        # per retrieval strategy, not global
  context_budget_ratio: 0.60        # use 60% of generator model's context window

debate:
  max_rounds: 2
  delta_metric: cosine_similarity   # embed Evidence Packages, compare cosine
  delta_threshold: 0.92             # if similarity > 0.92 between rounds, stop early

api:
  max_concurrent_per_provider: 2    # never fire more than 2 simultaneous calls per provider

output:
  stream_to_terminal: true
  stream_strategy: buffer_parallel_stream_sequential  # never raw parallel to terminal
  save_markdown: true
  save_json: true
  output_dir: ./codex_output
  debug_mode: false                 # true = save raw prompts + tool outputs

tools:
  linter_on_index: true             # run ruff + bandit + mypy during Phase 0
  sandbox_executor: false           # DANGEROUS: enable only in Docker
  static_analysis_only: true        # document AST limitation clearly in output

continuation:
  max_history_entries: 5            # older entries compressed into single paragraph
```

---

## STARTUP VALIDATION
```
Before any run:
├── config file exists + valid YAML
├── all assigned models exist in available_models registry
├── all assigned models have at least one API key (or are Ollama)
├── context_window defined for every assigned model
├── Ollama running (ping localhost:11434)
├── assigned Ollama models pulled (ollama list check)
├── nomic-embed-text pulled (required for embeddings)
├── project path exists + readable
├── output directory writable
└── any failure → clear error + stop before wasting tokens

--dry-run mode (adds):
├── show which teams would activate for this question
├── show top-5 chunks that would be retrieved (sample query)
├── estimate total API calls + rough token count
├── show fallback chain for each provider
└── exit without calling any model
```

---

## PHASE 0: INDEXER
```
Trigger: first run on project OR file hashes changed

Deterministic only — zero LLM calls:
├── .gitignore parser → filter node_modules/venv/__pycache__/binaries
├── file classifier → .py / .txt / .md / .yaml / .json / other / ignore
├── AST parser (tree-sitter):
│   ├── functions, classes, methods, imports
│   ├── call graph (static only — documented limitation)
│   ├── symbol index (authenticate() → callers, callees)
│   ├── inheritance graph
│   └── data flow (user input → validation → DB → output)
├── BM25 index → keyword/structural search
├── ChromaDB embeddings → semantic search (nomic-embed-text via Ollama)
├── config/env adjacency graph → links config.yaml → main.py → docker-compose → .env
├── linter pre-run (if enabled):
│   ├── ruff → style + common bugs
│   ├── bandit → security issues
│   └── mypy → type errors
│   └── results saved to: index/{hash}/linter_baseline.json
├── project manifest → compressed snapshot (NOT raw file tree):
│   ├── top-level directories only
│   ├── file counts per type
│   ├── key entry points (main.py, __init__.py, app.py, etc.)
│   ├── detected frameworks + libraries
│   └── size: target < 4000 tokens (fits any local model)
└── Repository Knowledge Base (persistent):
    ├── detected frameworks + architecture summary
    ├── important modules + known entry points
    ├── database layer + auth flow (if detected)
    ├── API routes
    └── updated incrementally on re-index

On subsequent runs:
├── compare file hashes → only re-index changed files
├── update ChromaDB + BM25 entries for changed files
├── re-run linter on changed files only
├── update Repository Knowledge Base incrementally
└── skip unchanged files entirely

NOTE: static AST cannot trace runtime-resolved imports (decorators,
dynamic imports, monkey patching). This limitation is documented
in every report under ## Analysis Limitations.
```

---

## PHASE 1: PLANNER
```
Model: config.planner.model (default: qwen2.5:7b via Ollama)
OllamaQueue: sequential, unloads after done

Input:
├── user question
├── compressed project manifest (< 4000 tokens)
└── Repository Knowledge Base summary

Output (strict JSON schema — no freeform text allowed):
{
  "question_type": "security|architecture|performance|bug|general|advisory",
  "complexity": "simple|medium|deep",
  "retrieval_queries": ["authentication flow", "JWT handling", ...],
  "specialist_teams": {
    "security":   { "probability": 0.72, "activate": true },
    "architect":  { "probability": 0.61, "activate": true },
    "optimizer":  { "probability": 0.88, "activate": false },  ← disabled in config
    "bug_hunter": { "probability": 0.45, "activate": false },
    "generalist": { "probability": 0.30, "activate": false }
  },
  "overall_confidence": 0.87,
  "low_confidence_flag": false
}

Rules:
├── only activates teams that are enabled: true in config
├── max 3 teams per run regardless of probabilities
├── teams activated if probability > 0.5 AND enabled in config
├── if overall_confidence < 0.6 AND generalist enabled → add generalist
├── if overall_confidence < 0.6 AND generalist disabled → HALT
│   output: "Low confidence in question classification.
│            Try rephrasing or enable generalist team in config."
│   do NOT silently proceed with wrong team selection
└── question_type = "advisory" → note that retrieval may return low confidence
```

---

## PHASE 2: RETRIEVAL
```
Pure Python — zero LLM calls, zero API cost

Four strategies run in parallel:
├── semantic search → ChromaDB top-K chunks (embedding cosine similarity)
├── BM25 keyword → structural matches on planner's retrieval_queries
├── AST symbol lookup → functions/classes named in question
│   └── expand to: callers, callees, inheritance, data flow edges
└── config/env adjacency → pull related config + test + env files

Post-processing:
├── merge + deduplicate across strategies
├── compute per-query confidence (not single global threshold):
│   ├── embedding: cosine > 0.6 = high, 0.45-0.6 = medium, < 0.45 = low
│   └── BM25: score relative to top-1 = high/medium/low
├── flag low-confidence queries individually (not the whole bundle)
├── token-budget each bundle using generator model's context_window × 0.60
│   └── config.retrieval.context_budget_ratio applied per team
└── retrieval coverage log:
    ├── files examined (with chunk IDs)
    ├── files in scope but not retrieved
    └── confidence scores per chunk

Output per activated team:
├── focused_context_{team}.md (token-budgeted for that team's generator)
├── retrieval_coverage_{team}.json
└── low_confidence_queries_{team}.json (if any)

IMPORTANT: each team sees ONLY their own context bundle.
No cross-contamination between teams during Phase 3.

Second retrieval pass (after Phase 3):
└── collect all missing_context fields from all Generator outputs
    → retrieve those files
    → make available to Mediator + Synthesizer
    (not before Critic runs — Critic works with same context as Generator)
```

---

## PHASE 3: SPECIALIST TEAMS

### OllamaQueue Scheduling
```
OllamaQueue manages all local model calls across all teams:
├── API-only calls: parallel, max 2 concurrent per provider
├── Ollama calls: strictly sequential (one model loaded at a time)
├── Mixed team example (Security: Ollama generator, Groq critic):
│   ├── Security Generator (Ollama) → queued, runs when GPU free
│   ├── Architect Generator (Gemini API) → runs in parallel immediately
│   ├── Security Critic (Groq) → starts when Generator output ready
│   └── Ollama unloads after each call: ollama stop {model}
└── Architect Critic (Mistral API) → parallel with Security Critic
```

### G→C→V Loop Per Team
```
GENERATOR
├── input: focused_context_{team}.md + question + role system prompt
├── context budget: 60% of model's context_window
└── output (structured JSON only):
    [
      {
        "claim_text": "SQL injection vulnerability",
        "evidence": "auth.py:line 45",
        "confidence_raw": 0.8,      ← model's raw estimate, NOT used directly
        "counter_hypothesis": "may be sanitized upstream",
        "missing_context": ["middleware.py", "sanitizer.py"]
      }
    ]

        ↓

PRE-CRITIC TOOL INJECTION (Python, not LLM):
├── for each claim's evidence reference:
│   ├── grep: extract exact lines from source file
│   ├── AST check: verify function/class exists at that location
│   └── import trace: check if mentioned module is actually imported
├── inject tool results into critic context
└── inject linter_baseline.json findings for relevant files

        ↓

CRITIC (Devil's Advocate built in)
├── input: Generator claims + tool injection results + same context
├── must: challenge every claim with specific counter-evidence
├── must: cite file:line to agree OR to kill a claim
├── cannot: agree/disagree without evidence
└── output:
    {
      "surviving_claims": [...],
      "killed_claims": [{ "claim": "...", "reason": "...", "evidence": "..." }],
      "new_claims": [...]   ← critic may find issues generator missed
    }

        ↓  (skip entirely if verifier blank in config)

VERIFIER
├── input: surviving claims + pre-run tool results (already computed above)
├── additional tools if needed (up to 3 tool calls max):
│   ├── grep pattern search
│   ├── ripgrep for cross-file patterns
│   ├── AST structural check
│   └── bandit/ruff output for specific file (from linter cache)
└── output: Evidence Package per claim:
    {
      "claim_id": "SEC-001",         ← stable ID assigned by claim_registry.py
      "claim_text": "SQL injection",
      "evidence": "auth.py:212",
      "tool_verified": true,
      "confidence_algorithmic": 0.81, ← computed by confidence_scorer.py (see below)
      "counter_argument": "...",
      "missing_context": [...]
    }

CONFIDENCE SCORING (algorithmic, not model-generated):
score = weighted average of:
├── retrieval_quality: similarity score of chunks used (0-1)
├── tool_verification: 1.0 if grep confirmed, 0.5 if AST only, 0.0 if neither
├── critic_agreement: 1.0 survived, 0.5 partially survived, 0.0 killed
└── linter_corroboration: 1.0 if linter flagged same issue, 0.0 if not

DELTA MEASUREMENT (early stopping):
├── after round 1: embed Evidence Package JSON with nomic-embed-text
├── after round 2: embed again
├── compute cosine similarity between embeddings
├── if similarity > 0.92 → stop (round 2 added nothing)
└── else → do round 2 (max rounds = config.debate.max_rounds)
```

### Claim Registry
```
claim_registry.py deduplicates across teams:
├── "SQL injection" (Security) + "unsanitized query" (Bug Hunter)
│   → semantic similarity check → same claim → CLAIM-017
├── each unique claim gets stable ID: TEAM-{n} format
│   e.g., SEC-001, ARCH-001, BUG-001
├── teams reference existing IDs when they find the same issue
└── Mediator works on Claim IDs, not text strings
```

---

## PHASE 4: MEDIATOR
```
Model: config.mediator.model (default: gemini-2.0-flash)
Single call — receives compact JSON only (Claim IDs + Evidence Packages)

Input: all Evidence Packages from all teams (by Claim ID)

Output:
{
  "agreements": [
    {
      "claim_id": "SEC-001",
      "teams": ["security", "bug_hunter"],
      "confidence_algorithmic": 0.91,
      "status": "confirmed"
    }
  ],
  "conflicts": [
    {
      "claim_id": "SEC-002",
      "claim_a": "security: SQL injection at auth.py:45",
      "claim_b": "architect: auth.py:45 sanitized upstream",
      "teams_involved": ["security", "architect"],
      "evidence_gap": ["middleware.py"],    ← specific files needed
      "status": "conflicted"
    }
  ],
  "unresolved": [
    {
      "claim_id": "ARCH-003",
      "reason": "insufficient evidence to confirm or deny",
      "status": "unresolved"
    }
  ]
}

Gap-filler retrieval (for each conflict):
├── fetch_file_chunks(evidence_gap files) → direct path-based fetch, no re-embedding
├── send ONLY conflict packet + new chunks to involved teams
├── one rebuttal round, hard cap — no exceptions
└── Mediator updates claim status after rebuttal

UNRESOLVED claims are NEVER forced to consensus.
They appear as-is in final report under ## Unresolved Disagreements.
```

---

## PHASE 5A: ANSWER WRITER
```
Model: config.answer_writer.model (default: mistral-large-latest)
Single call

Input:
├── original question
├── agreements (confirmed claims)
├── resolved conflicts
├── unresolved disagreements
├── retrieval coverage logs
├── missing_context second-pass results
└── state_summary from prior session (if continuation)

Streaming: buffered output, streams to terminal after full generation
(not raw parallel — user sees one clean stream)

Output → report_{session_id}.md:

## Answer
{direct answer to the question}

## High-Confidence Findings
{tool-verified claims, confidence > 0.75, with file:line citations}

## Low-Confidence Hypotheses
{claims 0.45-0.75, flagged — needs manual verification}

## Unresolved Disagreements
{never collapsed — shows conflicting claims + which teams disagreed}

## Analysis Limitations
- Static AST only: runtime-resolved imports not traced
- Files not retrieved: {list from retrieval_coverage}
- Low-confidence retrievals: {list of flagged queries}

## Retrieval Coverage
- Files examined: {list with chunk IDs}
- Files in scope, not retrieved: {list}
- Confidence per chunk: {scores}

## Files Examined + Citations
{every claim linked to source file:line}
```

---

## PHASE 5B: STATE COMPRESSOR
```
Model: config.state_compressor.model (default: qwen2.5:7b, local, cheap)
Separate job from Answer Writer — runs after report is saved

Input: full session data

Output: structured state_summary (NOT prose paragraph):
{
  "key_findings": ["SEC-001: SQLi confirmed auth.py:212", "ARCH-001: circular dep"],
  "open_questions": ["middleware sanitization unverified"],
  "relevant_file_hashes": { "auth.py": "sha256:abc", "middleware.py": "sha256:def" },
  "retrieved_chunk_ids": ["chunk_042", "chunk_117", ...],
  "unresolved_claim_ids": ["ARCH-003"]
}

This format lets Planner on continuation:
├── check if previously retrieved chunks are still valid (hash check)
├── skip re-retrieval of unchanged files
├── know exactly which claims are still open
└── avoid re-discovering what was already found
```

---

## SESSION JSON STRUCTURE
```json
{
  "session_id": "20260628_143022",
  "project_path": "/your/project",
  "project_fingerprint": "sha256:abc123",
  "question": "...",
  "question_type": "security",
  "teams_activated": ["security", "architect"],
  "phases": {
    "planner": {
      "model": "qwen2.5:7b",
      "output": {},
      "confidence": 0.87
    },
    "retrieval": {
      "queries": [],
      "chunks_retrieved": [],
      "coverage": {},
      "low_confidence_queries": []
    },
    "teams": {
      "security": {
        "generator": { "model": "deepseek-coder:6.7b", "claims": [] },
        "critic":    { "model": "llama-3.3-70b-versatile", "surviving": [], "killed": [] },
        "verifier":  { "model": "gemini-2.0-flash", "evidence_packages": [] },
        "rounds": 2,
        "delta_similarity": 0.94
      },
      "architect": { "..." }
    },
    "claim_registry": {
      "SEC-001": { "text": "SQL injection", "teams": ["security"], "status": "confirmed" },
      "ARCH-001": { "..." }
    },
    "mediator": {
      "model": "gemini-2.0-flash",
      "agreements": [],
      "conflicts": [],
      "unresolved": []
    },
    "answer_writer": { "model": "mistral-large-latest", "report_path": "..." },
    "state_compressor": { "model": "qwen2.5:7b", "state_summary": {} }
  },
  "continuation_history": [
    {
      "turn": 1,
      "question": "...",
      "state_summary": {}
    }
    // max 5 entries — older compressed into single paragraph
  ]
}
```

---

## CONTINUATION HANDLING
```
python codex_council.py --path ./project --question "..." --continue sessions/session_20260628_143022.json

System:
├── load session.json
├── check project_fingerprint:
│   ├── unchanged → reuse all cached chunks
│   └── changed → re-index changed files only + warn user
├── Planner re-runs with:
│   ├── new question
│   ├── state_summary (structured, not raw transcript)
│   └── Repository Knowledge Base (updated)
├── Retrieval:
│   ├── check retrieved_chunk_ids from state_summary → reuse if file unchanged
│   └── fetch only new context for new aspects of question
├── only affected teams re-run (not full pipeline)
├── Mediator + Answer Writer + State Compressor run again
├── append to continuation_history[] (max 5 entries)
│   → entries 6+ compressed into single paragraph by State Compressor
└── save updated session.json
```

---

## API KEY ROTATION + FALLBACK
```
Every single API call:
├── check all keys for provider → pick least-recently-used key
├── track tokens-per-minute per key → rotate proactively before limit
├── if call succeeds → mark key usage timestamp + token count
├── if 429 rate limit → try next key same provider immediately
├── if all keys for provider exhausted → wait 30s, retry once
├── if still failing → move to fallback chain:
│   groq fails    → cerebras → openrouter → local:qwen3:8b
│   gemini fails  → openrouter → local:gemma3:12b
│   mistral fails → openrouter → local:mistral:7b
│   deepseek fails→ openrouter → fireworks → local:deepseek-coder:6.7b
└── if ALL fallbacks fail:
    → proceed without that role
    → flag claim as "unreviewed" in output
    → continue pipeline (never crash on single model failure)

Concurrency cap:
└── max config.api.max_concurrent_per_provider simultaneous calls per provider
    (default: 2) — prevents simultaneous burst that trips rate limits
```

---

## REPOSITORY KNOWLEDGE BASE
```
File: codex_output/index/{project_hash}/repo_knowledge_base.json

Populated during Phase 0, updated incrementally:
{
  "project_path": "...",
  "project_fingerprint": "sha256:abc",
  "last_updated": "2026-06-28",
  "frameworks": ["FastAPI", "SQLAlchemy", "pytest"],
  "architecture_summary": "REST API with PostgreSQL backend...",
  "important_modules": ["auth.py", "database.py", "middleware.py"],
  "entry_points": ["main.py", "app.py"],
  "database_layer": ["models.py", "database.py"],
  "auth_flow": ["auth.py", "middleware.py", "routes/auth.py"],
  "api_routes": ["routes/"],
  "known_issues": [],       ← populated from linter baseline
  "session_history": []     ← list of past question types asked
}

Planner reads this instead of rediscovering every run.
Reduces manifest token count further.
Updated after every session with any new structural discoveries.
```

---

## DISPLAY / STREAMING STRATEGY
```
stream_strategy: buffer_parallel_stream_sequential

During Phase 3 (parallel API teams):
├── show progress indicators per team (not raw output):
│   [Security  ████░░░░] Generator running (deepseek-coder)
│   [Architect ██░░░░░░] Generator running (gemini-2.0-flash)
│   [Bug Hunt  ░░░░░░░░] Waiting for OllamaQueue
└── no raw parallel fragments to terminal — unreadable

During Phase 5 (Answer Writer):
└── full live streaming to terminal (single model, single stream)

All phase outputs saved to session.json incrementally:
└── crash at any phase → resume from that phase, not from start
    (execution DAG stored in session.json phases block)
```

---

## WHAT CHANGED FROM PREVIOUS VERSIONS AND WHY

| Removed | Reason |
|---------|--------|
| Scout Team | Redundant with Planner. Same job, extra VRAM cost. |
| Raw file tree to Planner | 200KB file tree overflows local 8B model context. Replaced with compressed manifest < 4000 tokens. |
| Permanent Devil's Advocate team | Critic role inside each team is same adversarial effect, 3x cheaper. |
| Full reports to cross-team debate | Token explosion. Mediator receives compact JSON only. |
| Model-generated confidence scores | LLMs poorly calibrated. Replaced with algorithmic scoring. |
| Single global retrieval threshold | Different strategies have different score distributions. Per-query confidence now. |
| Vague min_delta_threshold | Replaced with concrete cosine similarity on embedded Evidence Packages. |
| Synthesizer doing everything | Split into Answer Writer + State Compressor (different jobs, different models). |
| Unbounded continuation_history | Capped at 5 entries, older compressed. |

| Added | Reason |
|-------|--------|
| OllamaQueue | Correctly serializes local calls while API calls proceed freely. |
| Claim Registry with stable IDs | "SQL injection" + "unsanitized query" = same claim. Mediator works on IDs. |
| Repository Knowledge Base | Planner reuses structural knowledge across sessions. |
| Algorithmic confidence scoring | Evidence-based, not hallucinated. |
| Per-model context_window in registry | Retrieval budgets correctly per team. |
| Linter pre-run during indexing | Baseline of known issues, fed into Verifier context. |
| missing_context second retrieval pass | Generator flags are now acted on, not silently dropped. |
| Dry-run mode | Validate config + estimate cost before spending tokens. |
| Execution DAG in session.json | Resume from crashed phase, not from start. |
| Retrieval coverage report | Shows what was NOT examined — critical for security reviews. |
| Gap-filler retrieval in Mediator | Lightweight agent fetches missing evidence before conflict re-eval. |
| Per-provider concurrency cap | Prevents simultaneous burst that trips free tier rate limits. |
