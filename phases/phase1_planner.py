"""
Phase 1: Planner
Reads compressed manifest + repo knowledge base.
Classifies the question, selects relevant teams, generates retrieval queries.
Uses local Ollama model (sequential, no API cost).
"""

import json
import time
import urllib.request
from pathlib import Path
from typing import Optional
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()

# ── Ollama call ───────────────────────────────────────────────────────────────

def call_ollama(model: str, prompt: str, system: str = "") -> Optional[str]:
    """Call local Ollama model, return text response."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = json.dumps({
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0.0,   # deterministic — was 0.1, caused retrieval query
                                   # drift across identical repeated questions,
                                   # producing different context bundles run-to-run
            "num_predict": 1024,
        }
    }).encode()

    req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
            return data.get("message", {}).get("content", "")
    except Exception as e:
        console.print(f"[red]Ollama error ({model}): {e}[/red]")
        return None

# ── JSON extraction ───────────────────────────────────────────────────────────

def extract_json(text: str) -> Optional[dict]:
    """Extract JSON from model output — handles markdown code blocks."""
    if not text:
        return None
    # try direct parse first
    try:
        return json.loads(text.strip())
    except Exception:
        pass
    # strip markdown code fences
    for marker in ["```json", "```"]:
        if marker in text:
            parts = text.split(marker)
            for part in parts:
                part = part.strip().rstrip("`").strip()
                try:
                    return json.loads(part)
                except Exception:
                    continue
    # find first { ... } block
    start = text.find("{")
    end   = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end+1])
        except Exception:
            pass
    return None

# ── Planner prompt ────────────────────────────────────────────────────────────

PLANNER_SYSTEM = """You are a precise routing agent for a multi-agent code analysis system.
Your job: analyze a user question about a codebase and output a strict JSON routing plan.
You must output ONLY valid JSON — no preamble, no explanation, no markdown.
Be conservative: only activate teams directly relevant to the question."""

PLANNER_PROMPT_TEMPLATE = """You are analyzing a software project. Here is the project summary:

PROJECT MANIFEST:
{manifest}

REPOSITORY KNOWLEDGE:
{repo_kb}

USER QUESTION:
{question}

Output a JSON object with exactly these fields:

{{
  "question_type": "<one of: security, architecture, performance, bug, general, advisory>",
  "complexity": "<one of: simple, medium, deep>",
  "reasoning": "<1-2 sentences explaining your routing decision>",
  "retrieval_queries": ["<query1>", "<query2>", "<query3>"],
  "specialist_teams": {{
    "security":   {{"probability": 0.0, "activate": false}},
    "architect":  {{"probability": 0.0, "activate": false}},
    "optimizer":  {{"probability": 0.0, "activate": false}},
    "bug_hunter": {{"probability": 0.0, "activate": false}},
    "time_complexity": {{"probability": 0.0, "activate": false}},
    "generalist": {{"probability": 0.0, "activate": false}}
  }},
  "overall_confidence": 0.0,
  "low_confidence_flag": false
}}

Rules:  
- retrieval_queries: 2-4 search queries to find relevant source code chunks. These must be natural language phrases describing code concepts, NOT field names from the manifest. Examples: "user login authentication", "password hashing bcrypt", "JWT token validation", "session management". Bad examples: "auth_flow", "known_issues_count".
- probability: float 0.0-1.0 for how relevant each team is
- activate: true only if probability > 0.5 AND the team is relevant to this question
- overall_confidence: your confidence in this routing (0.0-1.0)
- low_confidence_flag: true if overall_confidence < 0.6
- question_type "advisory": for questions like "how should I implement X" with no existing code to analyze
- Max 3 teams should have activate: true
- Output ONLY the JSON object, nothing else."""

# ── Planner fallback (rule-based) ─────────────────────────────────────────────

SECURITY_KEYWORDS = {
    "security", "vulnerability", "vuln", "injection", "sql", "xss", "csrf",
    "auth", "authentication", "authorization", "password", "token", "secret",
    "api key", "encryption", "hash", "sanitize", "sanitization", "exploit",
    "attack", "malicious", "unsafe", "insecure", "permission", "privilege",
    "cors", "ssl", "tls", "certificate", "credential", "leak", "exposure"
}
ARCHITECT_KEYWORDS = {
    "architecture", "structure", "design", "pattern", "coupling", "cohesion",
    "dependency", "module", "layer", "separation", "abstraction", "interface",
    "refactor", "restructure", "organize", "circular", "import", "class",
    "inheritance", "composition", "solid", "dry", "scalab", "maintainab"
}
OPTIMIZER_KEYWORDS = {
    "performance", "slow", "speed", "optimize", "memory", "cpu", "bottleneck",
    "cache", "latency", "throughput", "efficient", "profil", "benchmark",
    "async", "concurrent", "parallel", "thread", "process", "io"
}
BUG_KEYWORDS = {
    "bug", "error", "exception", "crash", "fail", "broken", "wrong", "incorrect",
    "fix", "issue", "problem", "traceback", "stacktrace", "none", "null",
    "undefined", "key error", "type error", "attribute error", "index error",
    "why does", "why is", "not working", "doesn't work"
}
COMPLEXITY_KEYWORDS = {
    "complexity", "time complexity", "space complexity", "big o", "o(n)", "o(n^2)",
    "slow", "inefficient", "bottleneck", "scale", "performance", "optimize",
    "loop", "nested", "quadratic", "exponential", "recursion", "memoize",
    "cache", "algorithm", "data structure", "sorting", "searching"
}

def rule_based_planner(question: str, enabled_teams: list[str]) -> dict:
    """Fallback planner using keyword matching when LLM fails."""
    q = question.lower()

    scores = {
        "security":   sum(1 for kw in SECURITY_KEYWORDS   if kw in q),
        "architect":  sum(1 for kw in ARCHITECT_KEYWORDS  if kw in q),
        "optimizer":  sum(1 for kw in OPTIMIZER_KEYWORDS  if kw in q),
        "bug_hunter": sum(1 for kw in BUG_KEYWORDS        if kw in q),
        "complexity": sum(1 for kw in COMPLEXITY_KEYWORDS if kw in q),
        "generalist": 0,
    }
    max_score = max(scores.values()) if scores else 1

    # normalize to probabilities
    teams = {}
    for name, score in scores.items():
        prob = min(score / max(max_score, 1), 1.0)
        if max_score == 0:
            prob = 0.3  # default if no keywords matched
        teams[name] = {
            "probability": round(prob, 2),
            "activate": prob > 0.3 and name in enabled_teams
        }

    # ensure at least one team if nothing matched
    if not any(t["activate"] for t in teams.values()):
        if "bug_hunter" in enabled_teams:
            teams["bug_hunter"]["activate"] = True
            teams["bug_hunter"]["probability"] = 0.6
        elif enabled_teams:
            teams[enabled_teams[0]]["activate"] = True
            teams[enabled_teams[0]]["probability"] = 0.6

    # cap at 3 active teams
    active = [(n, t["probability"]) for n, t in teams.items() if t["activate"]]
    active.sort(key=lambda x: x[1], reverse=True)
    for name, _ in active[3:]:
        teams[name]["activate"] = False

    # generate simple retrieval queries
    words = [w for w in question.split() if len(w) > 3][:6]
    queries = [question[:80]] + [" ".join(words[i:i+3]) for i in range(0, min(len(words), 6), 3)]

    question_type = "general"
    if scores["security"] > scores["architect"] and scores["security"] > scores["bug_hunter"]:
        question_type = "security"
    elif scores["architect"] > scores["bug_hunter"]:
        question_type = "architecture"
    elif scores["bug_hunter"] > 0:
        question_type = "bug"
    elif scores["optimizer"] > 0:
        question_type = "performance"

    return {
        "question_type": question_type,
        "complexity": "medium",
        "reasoning": "Rule-based fallback routing (LLM planner unavailable).",
        "retrieval_queries": queries[:4],
        "specialist_teams": teams,
        "overall_confidence": 0.55,
        "low_confidence_flag": True,
    }

# ── Validate + fix planner output ─────────────────────────────────────────────

def validate_planner_output(plan: dict, enabled_teams: list[str], config: dict) -> dict:
    """Ensure plan is valid, fix minor issues, enforce rules."""
    valid_types = {"security", "architecture", "performance", "bug", "general", "advisory"}
    valid_complexity = {"simple", "medium", "deep"}

    if plan.get("question_type") not in valid_types:
        plan["question_type"] = "general"
    if plan.get("complexity") not in valid_complexity:
        plan["complexity"] = "medium"

    # ensure specialist_teams has all teams
    all_teams = ["security", "architect", "optimizer", "bug_hunter", "time_complexity", "generalist"]
    if "specialist_teams" not in plan:
        plan["specialist_teams"] = {}
    for team in all_teams:
        if team not in plan["specialist_teams"]:
            plan["specialist_teams"][team] = {"probability": 0.0, "activate": False}

    # enforce: only activate enabled teams
    for team in all_teams:
        if team not in enabled_teams:
            plan["specialist_teams"][team]["activate"] = False

    # enforce: max 3 active teams
    active = [(n, plan["specialist_teams"][n]["probability"])
              for n in all_teams if plan["specialist_teams"][n].get("activate")]
    active.sort(key=lambda x: x[1], reverse=True)
    for name, _ in active[3:]:
        plan["specialist_teams"][name]["activate"] = False

    # enforce: at least one team active (if any enabled)
    if enabled_teams and not any(
        plan["specialist_teams"][t].get("activate") for t in all_teams
    ):
        # activate highest probability enabled team
        probs = [(t, plan["specialist_teams"].get(t, {}).get("probability", 0)) for t in enabled_teams]
        probs.sort(key=lambda x: x[1], reverse=True)
        if probs:
            plan["specialist_teams"][probs[0][0]]["activate"] = True

    # clamp confidence
    conf = float(plan.get("overall_confidence", 0.7))
    plan["overall_confidence"] = max(0.0, min(1.0, conf))
    plan["low_confidence_flag"] = plan["overall_confidence"] < 0.6

    # ensure retrieval queries exist
    if not plan.get("retrieval_queries"):
        plan["retrieval_queries"] = ["code analysis", "main functionality"]

    return plan

# ── Main planner ──────────────────────────────────────────────────────────────

def run_planner(
    question: str,
    index_meta: dict,
    config: dict,
    session_state: Optional[dict] = None,
) -> dict:
    """
    Main Phase 1 entry point.
    Returns validated routing plan.
    """
    model = config.get("planner", {}).get("model", "qwen2.5:7b")

    # which teams are enabled in config
    team_names = ["security", "architect", "optimizer", "bug_hunter", "generalist", "time_complexity"]
    enabled_teams = [t for t in team_names if config.get(t, {}).get("enabled", False)]

    console.print(Panel(
        f"[bold cyan]Phase 1: Planner[/bold cyan]\n"
        f"Model:    [green]{model}[/green]\n"
        f"Question: [dim]{question[:80]}{'...' if len(question) > 80 else ''}[/dim]",
        expand=False
    ))

    # ── build context for planner ─────────────────────────────────────────────
    manifest = index_meta.get("manifest", {})
    repo_kb  = index_meta.get("repo_kb", {})

    # strip heavy fields from manifest to keep tokens low
    manifest_slim = {
        k: v for k, v in manifest.items()
        if k not in ("_manifest_tokens",)
    }

    # add continuation context if available
    continuation_context = ""
    if session_state and session_state.get("state_summary"):
        summary = session_state["state_summary"]
        continuation_context = f"\nPREVIOUS SESSION SUMMARY:\n{json.dumps(summary, indent=2)}"

    manifest_str = json.dumps(manifest_slim, indent=2)
    repo_kb_str  = json.dumps({
        "frameworks":      repo_kb.get("frameworks", []),
        "entry_points":    repo_kb.get("entry_points", []),
        "auth_flow":       repo_kb.get("auth_flow", []),
        "database_layer":  repo_kb.get("database_layer", []),
        "api_routes":      repo_kb.get("api_routes", []),
        "known_issues_count": repo_kb.get("known_issues_count", 0),
    }, indent=2)

    prompt = PLANNER_PROMPT_TEMPLATE.format(
        manifest=manifest_str + continuation_context,
        repo_kb=repo_kb_str,
        question=question,
    )

    # ── call planner model ────────────────────────────────────────────────────
    console.print(f"  [dim]Calling {model}...[/dim]")
    start = time.time()
    raw_output = call_ollama(model, prompt, PLANNER_SYSTEM)
    elapsed = time.time() - start
    console.print(f"  [dim]Planner responded in {elapsed:.1f}s[/dim]")

    # ── parse output ──────────────────────────────────────────────────────────
    plan = None
    if raw_output:
        plan = extract_json(raw_output)

    if plan is None:
        console.print("[yellow]Planner LLM output unparseable. Using rule-based fallback.[/yellow]")
        if raw_output:
            console.print(f"[dim]Raw output: {raw_output[:200]}[/dim]")
        plan = rule_based_planner(question, enabled_teams)

    # ── validate + fix ────────────────────────────────────────────────────────
    plan = validate_planner_output(plan, enabled_teams, config)

    # ── handle low confidence ─────────────────────────────────────────────────
    if plan["low_confidence_flag"]:
        if not any(plan["specialist_teams"].get(t, {}).get("activate") for t in team_names):
            console.print(
                "\n[red bold]Planner confidence too low and no teams activated.[/red bold]\n"
                "Try rephrasing your question more specifically.\n"
                "Example: instead of 'review my code', try 'find security vulnerabilities in authentication'\n"
            )
            # don't exit — let caller decide
            plan["halt_recommended"] = True
        else:
            console.print(
                f"[yellow]Low confidence ({plan['overall_confidence']:.0%}). "
                f"Proceeding with best-guess routing.[/yellow]"
            )

    # ── display routing table ─────────────────────────────────────────────────
    table = Table(title="Planner Routing", show_header=True)
    table.add_column("Team",       style="cyan")
    table.add_column("Probability", justify="right")
    table.add_column("Activated",  justify="center")

    for team in team_names:
        t = plan["specialist_teams"].get(team, {})
        prob    = t.get("probability", 0.0)
        active  = t.get("activate", False)
        style   = "green" if active else "dim"
        table.add_row(
            f"[{style}]{team}[/{style}]",
            f"[{style}]{prob:.0%}[/{style}]",
            f"[green]✓[/green]" if active else "[dim]✗[/dim]",
        )

    console.print(table)
    console.print(f"  Question type: [cyan]{plan['question_type']}[/cyan]  "
                  f"Complexity: [cyan]{plan['complexity']}[/cyan]  "
                  f"Confidence: [cyan]{plan['overall_confidence']:.0%}[/cyan]")
    console.print(f"  Retrieval queries: {plan['retrieval_queries']}")
    if plan.get("reasoning"):
        console.print(f"  Reasoning: [dim]{plan['reasoning']}[/dim]")

    console.print(f"\n[bold green]✓ Phase 1 complete.[/bold green]\n")
    return plan


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from core.config_loader import load_config
    from phases.phase0_indexer import run_indexer

    if len(sys.argv) < 3:
        print("Usage: python phase1_planner.py <project_path> <question>")
        sys.exit(1)

    project_path = sys.argv[1]
    question     = sys.argv[2]

    cfg        = load_config()
    index_meta = run_indexer(project_path, cfg)
    plan       = run_planner(question, index_meta, cfg)

    print("\nFinal plan:")
    print(json.dumps(plan, indent=2))