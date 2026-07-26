"""
Phase 5: Answer Writer + State Compressor
Two separate jobs, two separate models.
Answer Writer: produces the final markdown report.
State Compressor: produces compact state for continuation (not raw transcript).
"""

import json
import time
import hashlib
from pathlib import Path
from typing import Optional
from rich.console import Console
from rich.panel import Panel

console = Console()


# ── Answer Writer ─────────────────────────────────────────────────────────────

ANSWER_WRITER_SYSTEM = """You are a technical report writer. You receive analysis findings from
multiple specialist code review teams and write a clear, well-organized markdown report.

Write in plain, direct prose. Use markdown headers to organize sections.
Be specific — always reference file names and line numbers when available.
Do not invent findings that weren't given to you. Only report what's in the data."""


PLACEHOLDER_ROOT_CAUSE = "Not analyzed (no verifier configured for this team)."


def _strip_unverified_packages(packages: list[dict]) -> list[dict]:
    """Packages with no real verifier analysis carry a placeholder root_cause
    and empty fix_options/code_sketch. Previously the Answer Writer was just
    *told* not to invent detail for these -- confirmed inconsistent in
    practice (obeyed for one finding, ignored for two others in the same
    run). Fix: physically remove the empty/placeholder fields here so there
    is nothing left in the JSON for the model to elaborate on. Only
    claim_id, claim_text, evidence, severity, and confidence survive for
    unverified findings.
    """
    stripped = []
    for pkg in packages:
        if pkg.get("root_cause") == PLACEHOLDER_ROOT_CAUSE:
            stripped.append({
                "claim_id": pkg.get("claim_id", ""),
                "claim_text": pkg.get("claim_text", ""),
                "evidence": pkg.get("evidence", ""),
                "severity": pkg.get("severity", ""),
                "confidence_algorithmic": pkg.get("confidence_algorithmic", 0),
                "_unverified": True,
            })
        else:
            stripped.append(pkg)
    return stripped


def build_answer_prompt(
    question: str,
    mediation: dict,
    retrieval_results: dict,
    missing_context_files: list[str],
    discussions: Optional[dict] = None,
) -> str:
    agreements  = _strip_unverified_packages(mediation.get("agreements", []))
    conflicts   = mediation.get("conflicts", [])
    resolved    = _strip_unverified_packages(mediation.get("resolved_conflicts", []))
    unresolved  = _strip_unverified_packages(mediation.get("unresolved", []))
    summary     = mediation.get("summary", "")

    # build retrieval coverage info
    files_examined = set()
    for team_name, result in retrieval_results.items():
        for chunk in result.get("chunks", []):
            files_examined.add(chunk.get("rel_path", chunk.get("file", "")))

    sections = [
        f"QUESTION: {question}\n",
        f"MEDIATOR SUMMARY: {summary}\n",
    ]

    if agreements:
        sections.append("AGREEMENTS (confirmed by multiple teams):")
        sections.append(json.dumps(agreements, indent=2))

    if resolved:
        sections.append("\nRESOLVED CONFLICTS:")
        sections.append(json.dumps(resolved, indent=2))

    if unresolved:
        sections.append("\nFINDINGS (high/medium/low confidence, not cross-validated):")
        sections.append(json.dumps(unresolved, indent=2))

    if conflicts and not resolved:
        sections.append("\nUNRESOLVED CONFLICTS (could not gather enough evidence):")
        sections.append(json.dumps(conflicts, indent=2))

    sections.append(f"\nFILES EXAMINED: {sorted(files_examined)}")
    if missing_context_files:
        sections.append(f"\nFILES FLAGGED AS NEEDED BUT NOT RETRIEVED: {missing_context_files}")

    if discussions:
        sections.append("\nCROSS-TEAM DISCUSSION (teams reacting to each other's findings):")
        for team_name, disc in discussions.items():
            obs = disc.get("cross_team_observations", "")
            reactions = disc.get("reactions", [])
            if obs:
                sections.append(f"- {team_name} observation: {obs}")
            for r in reactions:
                if r.get("stance") in ("disagree", "partial_agree"):
                    sections.append(
                        f"- {team_name} {r.get('stance')} with {r.get('target_team')}'s "
                        f"{r.get('target_claim_id')}: {r.get('reasoning')}"
                    )

    data_block = "\n".join(sections)

    prompt = f"""{data_block}

Write a DETAILED markdown report using ONLY the findings above.
This report will be handed to an AI coding assistant (Claude) to implement fixes,
so each finding needs enough detail to act on directly. Do not compress or summarize
the root_cause, fix_options, recommended_approach, or code_sketch fields -- reproduce them in full.

CRITICAL — DO NOT FABRICATE: some findings above are tagged "_unverified": true.
Those have ONLY claim_text, evidence, and severity -- root_cause, fix_options, and
code_sketch were deliberately stripped because no verifier ever analyzed them.
For any "_unverified": true finding you MUST NOT invent a root cause, fix options,
or code sketch -- there is nothing to reproduce for those fields. Report only:
claim_text, evidence (file:line), and severity. Then write literally:
"Root cause not analyzed -- no verifier ran on this finding. Manual investigation required
before implementing any fix." Do not guess at what the underlying bug might be.

Structure:
## Answer
Direct answer to the question in 2-4 sentences.

## High-Confidence Findings
For EACH finding with confidence >= 0.7 or in AGREEMENTS, check its "_unverified" field FIRST:
- If "_unverified" is missing or false: write a full subsection:
### [SEVERITY] claim_id: one-line title
- **File:** file:line
- **Root Cause:** full root_cause text
- **Fix Options:**
  - Option 1 (approach name): description -- tradeoffs
  - Option 2 (approach name): description -- tradeoffs
- **Recommended:** recommended_approach text
- **Code Sketch:**
  ```
  code_sketch content
  ```
- If "_unverified" is true: do NOT write the subsection above. Instead write only:
### [SEVERITY] claim_id: one-line title
- **File:** file:line
- **Root cause not analyzed** -- no verifier ran on this finding, even though it was
  confirmed by multiple teams. Manual investigation required before implementing any fix.
  Do not invent a root cause, fix options, or code sketch for this finding.
If none, write "No high-confidence findings."

## Lower-Confidence Findings
Same rule as above: check "_unverified" FIRST for each finding with confidence < 0.7.
- If "_unverified" is missing or false: use the same full subsection format as High-Confidence
  Findings, but mark it "needs manual verification before implementing."
- If "_unverified" is true: use the same bare template as the High-Confidence section's
  unverified case above -- do NOT invent root cause, fix options, or code sketch here either.
If none, write "No lower-confidence findings."

## Cross-Team Discussion
Summarize any disagreements or additional context teams surfaced when reviewing each other's work.
If none, write "No cross-team discussion occurred (single team or no reactions)."

## Unresolved Disagreements
If there were conflicts between teams that couldn't be resolved, describe them here with both sides' reasoning.
If none, write "No disagreements between teams."

## Analysis Limitations
- This analysis used static code review only (no runtime execution).
- Files examined: list the files.
- Files that would help but weren't retrieved: list if any.

## Recommendations
Prioritized list of next steps, referencing specific claim_ids, in the order Claude should tackle them.

Output only the markdown report, starting with "## Answer"."""
    return prompt


def _inconclusive_report(question: str, mediation: dict) -> str:
    """Zero evidence packages reached Phase 5 — extraction/generation failed
    upstream. Must not present this as a clean security review."""
    return (
        "## Answer\n"
        f"Analysis of \"{question}\" produced **no usable findings** — this is "
        "not a clean bill of health. The pipeline failed to extract structured "
        "findings from the specialist teams' output (see debug prose files in "
        "codex_output/), so no conclusion can be drawn about the code in scope.\n\n"
        "## High-Confidence Findings\nNone — extraction failed upstream.\n\n"
        "## Lower-Confidence Findings\nNone — extraction failed upstream.\n\n"
        "## Unresolved Disagreements\nN/A — no findings to disagree on.\n\n"
        "## Analysis Limitations\n"
        "- **Pipeline failure, not a clean scan.** Zero evidence packages reached "
        "the answer writer. Do not treat this as confirmation the code is safe.\n"
        "- Check codex_output/debug_prose_*.txt for raw generator output and "
        "why extraction failed.\n\n"
        "## Recommendations\n"
        "1. Inspect debug prose files — likely extractor/generator model failure "
        "(wrong model loaded, prompt confusion, or extractor regex fallback).\n"
        "2. Re-run once root cause fixed. Do not skip re-review based on this report."
    )


def run_answer_writer(
    question: str,
    mediation: dict,
    retrieval_results: dict,
    config: dict,
    discussions: Optional[dict] = None,
) -> str:
    """Produce the final markdown report."""
    from phases.phase3_teams import call_model

    model = config.get("answer_writer", {}).get("model", "mistral-large-latest")

    console.print(Panel(
        f"[bold cyan]Phase 5a: Answer Writer[/bold cyan]\n"
        f"Model: [green]{model}[/green]",
        expand=False
    ))

    total_evidence = (
        len(mediation.get("agreements", []))
        + len(mediation.get("unresolved", []))
        + len(mediation.get("resolved_conflicts", []))
        + len(mediation.get("conflicts", []))
    )
    if total_evidence == 0:
        console.print("[yellow]No evidence packages — writing inconclusive report, skipping LLM.[/yellow]")
        report = _inconclusive_report(question, mediation)
        console.print(f"\n[bold green]✓ Phase 5a complete.[/bold green] ({len(report)} chars)\n")
        return report

    missing_context = []
    for c in mediation.get("conflicts", []):
        missing_context.extend(c.get("missing_files", []))

    prompt = build_answer_prompt(
        question, mediation, retrieval_results, list(set(missing_context)), discussions
    )

    messages = [
        {"role": "system", "content": ANSWER_WRITER_SYSTEM},
        {"role": "user",   "content": prompt},
    ]

    console.print(f"  [dim]Writing report ({model})...[/dim]")
    start = time.time()
    report = call_model(model, messages, config, max_tokens=6000)
    elapsed = time.time() - start
    console.print(f"  [dim]Report written in {elapsed:.1f}s[/dim]")

    if not report:
        console.print("[yellow]Answer writer failed — generating fallback report[/yellow]")
        report = _fallback_report(question, mediation)

    # ensure it starts cleanly
    report = report.strip()
    if not report.startswith("#"):
        report = "## Answer\n" + report

    console.print(f"\n[bold green]✓ Phase 5a complete.[/bold green] ({len(report)} chars)\n")
    return report


def _fallback_report(question: str, mediation: dict) -> str:
    """Build a basic report without LLM if Answer Writer fails."""
    lines = [
        "## Answer",
        f"Analysis of: {question}",
        "",
        "## High-Confidence Findings",
    ]
    unresolved = mediation.get("unresolved", [])
    high_conf = [u for u in unresolved if u.get("confidence", 0) >= 0.7]
    if high_conf:
        for u in high_conf:
            lines.append(f"- **{u.get('claim_id','')}** ({u.get('severity','')}): {u.get('claim_text','')} — `{u.get('evidence','')}`")
    else:
        lines.append("No high-confidence findings.")

    lines.append("\n## Lower-Confidence Findings")
    low_conf = [u for u in unresolved if u.get("confidence", 0) < 0.7]
    if low_conf:
        for u in low_conf:
            lines.append(f"- **{u.get('claim_id','')}** ({u.get('severity','')}): {u.get('claim_text','')} — `{u.get('evidence','')}`")
    else:
        lines.append("No lower-confidence findings.")

    lines.append("\n## Unresolved Disagreements")
    conflicts = mediation.get("conflicts", [])
    if conflicts:
        for c in conflicts:
            lines.append(f"- {c.get('claim_text_a','')} vs {c.get('claim_text_b','')}")
    else:
        lines.append("No disagreements between teams.")

    lines.append("\n## Analysis Limitations")
    lines.append("- Static code review only.")
    lines.append("- Report generated via fallback (Answer Writer model unavailable).")

    return "\n".join(lines)


# ── State Compressor ───────────────────────────────────────────────────────────

STATE_COMPRESSOR_SYSTEM = """You compress analysis session data into a compact structured summary
for future reference. Output ONLY valid JSON."""


def run_state_compressor(
    question: str,
    mediation: dict,
    plan: dict,
    config: dict,
) -> dict:
    """Produce compact, structured state for continuation. NOT prose paragraphs."""
    from phases.phase3_teams import call_model

    model = config.get("state_compressor", {}).get("model", "qwen2.5:7b")

    console.print(Panel(
        f"[bold cyan]Phase 5b: State Compressor[/bold cyan]\n"
        f"Model: [green]{model}[/green]",
        expand=False
    ))

    # build structured state directly — no need for LLM for the core structure
    all_packages = mediation.get("all_packages", [])

    key_findings = []
    for u in mediation.get("unresolved", []):
        key_findings.append(f"{u.get('claim_id','')}: {u.get('claim_text','')[:80]}")
    for a in mediation.get("agreements", []):
        key_findings.append(f"{','.join(a.get('claim_ids',[]))}: {a.get('claim_text','')[:80]}")

    open_questions = []
    for c in mediation.get("conflicts", []):
        if not any(r.get("claim_id_a") == c.get("claim_id_a") for r in mediation.get("resolved_conflicts", [])):
            open_questions.append(f"{c.get('claim_id_a','')} vs {c.get('claim_id_b','')}: {c.get('conflict_reason','')}")

    relevant_files = {}
    for pkg in all_packages:
        evidence = pkg.get("evidence", "")
        if ":" in evidence:
            fname = evidence.split(":")[0]
            relevant_files[fname] = relevant_files.get(fname, 0) + 1

    state_summary = {
        "key_findings":          key_findings[:15],
        "open_questions":        open_questions[:10],
        "relevant_files":        list(relevant_files.keys())[:20],
        "unresolved_claim_ids":  [u.get("claim_id","") for u in mediation.get("unresolved", [])],
        "teams_consulted":       list(plan.get("specialist_teams", {}).keys()),
        "question_type":         plan.get("question_type", ""),
        "last_question":         question,
    }

    console.print(f"  Key findings: [cyan]{len(state_summary['key_findings'])}[/cyan]")
    console.print(f"  Open questions: [cyan]{len(state_summary['open_questions'])}[/cyan]")
    console.print(f"  Relevant files tracked: [cyan]{len(state_summary['relevant_files'])}[/cyan]")
    console.print(f"\n[bold green]✓ Phase 5b complete.[/bold green]\n")

    return state_summary


# ── Session save ───────────────────────────────────────────────────────────────

def save_session(
    question: str,
    project_path: str,
    plan: dict,
    retrieval_results: dict,
    team_results: dict,
    mediation: dict,
    report: str,
    state_summary: dict,
    config: dict,
    continuation_history: Optional[list] = None,
) -> str:
    """Save full session to JSON, return session file path."""
    output_dir = Path(config.get("output", {}).get("output_dir", "./codex_output"))
    sessions_dir = output_dir / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)

    session_id = time.strftime("%Y%m%d_%H%M%S")
    project_hash = hashlib.sha256(str(Path(project_path).resolve()).encode()).hexdigest()[:12]

    # trim team results for storage (don't store full bundles, just summaries)
    trimmed_teams = {}
    for team_name, result in team_results.items():
        trimmed_teams[team_name] = {
            "evidence_packages": result.get("evidence_packages", []),
            "rounds_run":        result.get("rounds_run", 0),
            "generator_model":   result.get("generator_model", ""),
            "critic_model":      result.get("critic_model", ""),
            "verifier_model":    result.get("verifier_model", ""),
        }

    max_history = config.get("continuation", {}).get("max_history_entries", 5)
    history = continuation_history or []
    history.append({
        "turn":     len(history) + 1,
        "question": question,
        "state_summary": state_summary,
    })
    if len(history) > max_history:
        # compress older entries into one summary entry
        older = history[:-max_history]
        compressed_note = {
            "turn": "compressed",
            "question": f"[{len(older)} earlier questions compressed]",
            "state_summary": {
                "key_findings": list(set(
                    f for h in older for f in h.get("state_summary", {}).get("key_findings", [])
                ))[:10]
            }
        }
        history = [compressed_note] + history[-max_history:]

    session_data = {
        "session_id":         session_id,
        "project_path":       str(Path(project_path).resolve()),
        "project_hash":       project_hash,
        "question":           question,
        "question_type":      plan.get("question_type", ""),
        "teams_activated":    [t for t, v in plan.get("specialist_teams", {}).items() if v.get("activate")],
        "phases": {
            "planner":   {"output": plan},
            "teams":     trimmed_teams,
            "mediator":  {
                "agreements":         mediation.get("agreements", []),
                "conflicts":          mediation.get("conflicts", []),
                "unresolved":         mediation.get("unresolved", []),
                "resolved_conflicts": mediation.get("resolved_conflicts", []),
                "summary":            mediation.get("summary", ""),
            },
            "report":    {"markdown": report},
        },
        "state_summary":        state_summary,
        "continuation_history": history,
        "created_at":            time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    session_file = sessions_dir / f"session_{session_id}.json"
    session_file.write_text(json.dumps(session_data, indent=2), encoding="utf-8")

    return str(session_file)


def save_report(report: str, question: str, config: dict) -> str:
    """Save markdown report to file."""
    output_dir = Path(config.get("output", {}).get("output_dir", "./codex_output"))
    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    report_file = reports_dir / f"report_{timestamp}.md"

    header = f"# Codex Council Report\n\n**Question:** {question}\n\n**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n---\n\n"
    report_file.write_text(header + report, encoding="utf-8")

    return str(report_file)


def load_session(session_path: str) -> Optional[dict]:
    """Load a previous session for continuation."""
    path = Path(session_path)
    if not path.exists():
        console.print(f"[red]Session file not found: {session_path}[/red]")
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        console.print(f"[red]Failed to load session: {e}[/red]")
        return None


# ── Main phase 5 entry ────────────────────────────────────────────────────────

def run_phase5(
    question: str,
    project_path: str,
    plan: dict,
    retrieval_results: dict,
    team_results: dict,
    mediation: dict,
    config: dict,
    continuation_history: Optional[list] = None,
    discussions: Optional[dict] = None,
) -> dict:
    """Main Phase 5 entry point. Runs Answer Writer + State Compressor, saves everything."""
    report = run_answer_writer(question, mediation, retrieval_results, config, discussions)
    state_summary = run_state_compressor(question, mediation, plan, config)

    report_path  = save_report(report, question, config)
    session_path = save_session(
        question, project_path, plan, retrieval_results,
        team_results, mediation, report, state_summary, config,
        continuation_history,
    )

    console.print(Panel(
        f"[bold green]✓ Analysis Complete[/bold green]\n\n"
        f"Report:  [cyan]{report_path}[/cyan]\n"
        f"Session: [cyan]{session_path}[/cyan]",
        expand=False
    ))

    return {
        "report":        report,
        "report_path":   report_path,
        "session_path":  session_path,
        "state_summary": state_summary,
    }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from core.config_loader import load_config
    from phases.phase0_indexer import run_indexer
    from phases.phase1_planner import run_planner
    from phases.phase2_retrieval import run_retrieval
    from phases.phase3_teams import run_teams
    from phases.phase4_mediator import run_mediator

    if len(sys.argv) < 3:
        print("Usage: python phase5_synthesizer.py <project_path> <question>")
        sys.exit(1)

    project_path = sys.argv[1]
    question     = sys.argv[2]

    cfg        = load_config()
    index_meta = run_indexer(project_path, cfg)
    plan       = run_planner(question, index_meta, cfg)
    retrieval  = run_retrieval(plan, index_meta, cfg)
    teams      = run_teams(plan, retrieval, question, cfg, index_meta)

    from phases.phase3b_discussion import run_cross_team_discussion
    discussions = run_cross_team_discussion(teams, question, cfg)

    mediation  = run_mediator(teams, question, index_meta, cfg)
    final      = run_phase5(question, project_path, plan, retrieval, teams, mediation, cfg, discussions=discussions)

    print("\n" + "="*60)
    print("FINAL REPORT:")
    print("="*60)
    print(final["report"])