"""
Phase 4: Mediator
Takes all Evidence Packages from all teams.
Extracts conflicts, agreements, and unresolved items.
Triggers targeted gap-fill retrieval for conflicted claims.
Single API call — never sees full reports, only compact JSON.
"""

import json
import time
import urllib.request
import urllib.error
from pathlib import Path
from typing import Optional
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()

PLACEHOLDER_ROOT_CAUSE = "Not analyzed (no verifier configured for this team)."


def _enrich_agreements_from_source(agreements: list[dict], all_packages: list[dict]) -> list[dict]:
    """Mediator's own JSON schema for agreements never includes root_cause --
    it's synthesized fresh by the mediator LLM from claim_text alone. That
    means agreements arrive with NO signal (real or placeholder) about
    whether any verifier ever analyzed the underlying claims, unlike
    unresolved/conflicts which at least inherit source package shape.
    Look up each agreement's constituent claim_ids against the full source
    packages (which DO carry real root_cause when a verifier ran) and either
    attach real analysis or explicitly tag _unverified so the Answer Writer
    has something concrete to check instead of nothing.
    """
    pkg_map = {p.get("claim_id"): p for p in all_packages if p.get("claim_id")}
    for agreement in agreements:
        claim_ids = agreement.get("claim_ids", [])
        real_source = None
        for cid in claim_ids:
            src = pkg_map.get(cid)
            if src and src.get("root_cause") and src.get("root_cause") != PLACEHOLDER_ROOT_CAUSE:
                real_source = src
                break
        if real_source:
            agreement["root_cause"] = real_source.get("root_cause", "")
            agreement["fix_options"] = real_source.get("fix_options", [])
            agreement["recommended_approach"] = real_source.get("recommended_approach", "")
            agreement["code_sketch"] = real_source.get("code_sketch", "")
            agreement["_unverified"] = False
        else:
            agreement["_unverified"] = True
    return agreements


def _enrich_resolved_conflicts_from_source(resolved: list[dict], all_packages: list[dict]) -> list[dict]:
    """Same fix, applied to resolved_conflicts -- resolve_conflict() also
    never carries root_cause forward from either side's source package."""
    pkg_map = {p.get("claim_id"): p for p in all_packages if p.get("claim_id")}
    for item in resolved:
        candidate_ids = [item.get("winning_claim_id"), item.get("claim_id_a"), item.get("claim_id_b")]
        real_source = None
        for cid in candidate_ids:
            src = pkg_map.get(cid)
            if src and src.get("root_cause") and src.get("root_cause") != PLACEHOLDER_ROOT_CAUSE:
                real_source = src
                break
        if real_source:
            item["root_cause"] = real_source.get("root_cause", "")
            item["fix_options"] = real_source.get("fix_options", [])
            item["recommended_approach"] = real_source.get("recommended_approach", "")
            item["code_sketch"] = real_source.get("code_sketch", "")
            item["_unverified"] = False
        else:
            item["_unverified"] = True
    return resolved

# ── Mediator prompt ───────────────────────────────────────────────────────────

def _enrich_unresolved_from_source(unresolved: list[dict], all_packages: list[dict]) -> list[dict]:
    """Unresolved items (both the single-team direct-build path and the
    multi-team mediator LLM schema) never carry root_cause either -- same
    structural gap as agreements had. A prior run showing correctly-flat
    unresolved findings was the model choosing not to fabricate that time,
    not this pipeline enforcing it -- confirmed by a later run where an
    unresolved-shaped finding (via agreements enrichment gap) got fully
    invented detail. Close it the same way: look up real root_cause by
    claim_id, tag _unverified when none exists.
    """
    pkg_map = {p.get("claim_id"): p for p in all_packages if p.get("claim_id")}
    for item in unresolved:
        src = pkg_map.get(item.get("claim_id"))
        if src and src.get("root_cause") and src.get("root_cause") != PLACEHOLDER_ROOT_CAUSE:
            item["root_cause"] = src.get("root_cause", "")
            item["fix_options"] = src.get("fix_options", [])
            item["recommended_approach"] = src.get("recommended_approach", "")
            item["code_sketch"] = src.get("code_sketch", "")
            item["_unverified"] = False
        else:
            item["_unverified"] = True
    return unresolved


MEDIATOR_SYSTEM = """You are a precise conflict detection agent for a multi-team code analysis system.
You receive Evidence Packages from multiple specialist teams and identify:
1. Agreements — multiple teams found the same issue
2. Conflicts — teams contradict each other on the same code area
3. Unresolved — single-team findings with low confidence

Output ONLY valid JSON. No explanation outside the JSON object."""

MEDIATOR_PROMPT = """Multiple specialist teams analyzed this codebase. Here are their Evidence Packages:

{packages_json}

Analyze these packages and output a JSON object with exactly these fields:

{{
  "agreements": [
    {{
      "claim_ids": ["BUG-001", "SEC-002"],
      "claim_text": "unified description of what both teams found",
      "evidence": "file.py:line",
      "teams": ["bug_hunter", "security"],
      "confidence": 0.85,
      "severity": "high"
    }}
  ],
  "conflicts": [
    {{
      "claim_id_a": "BUG-003",
      "claim_text_a": "team A's claim",
      "team_a": "bug_hunter",
      "claim_id_b": "ARCH-001",
      "claim_text_b": "team B's contradicting claim",
      "team_b": "architect",
      "evidence": "file.py:line",
      "conflict_reason": "one sentence explaining the contradiction",
      "missing_files": ["file_that_would_resolve_this.py"]
    }}
  ],
  "unresolved": [
    {{
      "claim_id": "BUG-004",
      "claim_text": "finding only one team mentioned",
      "evidence": "file.py:line",
      "team": "bug_hunter",
      "confidence": 0.65,
      "severity": "medium",
      "reason": "single team, low confidence, or insufficient evidence"
    }}
  ],
  "summary": "2-3 sentence overview of what was found across all teams"
}}

Rules:
- Two claims CONFLICT if they reference the same file/function but reach opposite conclusions
- Two claims AGREE if they describe the same issue (even with different wording)
- A claim is UNRESOLVED if only one team found it OR confidence < 0.6
- missing_files: list specific files that would resolve the conflict
- Output ONLY the JSON object"""


# ── Gap-fill retrieval ────────────────────────────────────────────────────────

def fetch_file_chunks(file_paths: list[str], project_path: str, max_chars: int = 3000) -> str:
    """
    Directly read specific files for gap-fill retrieval.
    No embedding needed — path-based fetch.
    """
    result_parts = []
    for rel_path in file_paths:
        full_path = Path(project_path) / rel_path.strip()
        if not full_path.exists():
            # try case-insensitive search
            parent = full_path.parent
            name = full_path.name.lower()
            if parent.exists():
                for f in parent.iterdir():
                    if f.name.lower() == name:
                        full_path = f
                        break
        if full_path.exists():
            try:
                content = full_path.read_text(encoding="utf-8", errors="ignore")
                result_parts.append(
                    f"## Gap-fill: {rel_path}\n```\n{content[:max_chars]}\n```"
                )
            except Exception as e:
                result_parts.append(f"## Gap-fill: {rel_path}\n[Error reading file: {e}]")
        else:
            result_parts.append(f"## Gap-fill: {rel_path}\n[File not found in project]")

    return "\n\n".join(result_parts)


# ── Conflict re-evaluation ────────────────────────────────────────────────────

CONFLICT_RESOLVER_SYSTEM = """You are a conflict resolver for code analysis findings.
You receive two contradicting claims about the same code, plus additional context fetched to resolve the conflict.
Output ONLY a JSON object with your verdict."""

def resolve_conflict(
    conflict: dict,
    gap_fill_context: str,
    config: dict,
) -> dict:
    """
    Single targeted call to resolve one conflict using gap-fill context.
    Uses mediator model — one rebuttal round, hard cap.
    """
    from phases.phase3_teams import call_model
    from core.config_loader import get_provider

    model = config.get("mediator", {}).get("model", "gemini-2.0-flash")

    prompt = f"""Two teams have conflicting findings about the same code.

CLAIM A (Team: {conflict.get('team_a', '?')}):
{conflict.get('claim_text_a', '')}
Evidence: {conflict.get('claim_id_a', '')}

CLAIM B (Team: {conflict.get('team_b', '?')}):
{conflict.get('claim_text_b', '')}
Evidence: {conflict.get('claim_id_b', '')}

Conflict reason: {conflict.get('conflict_reason', '')}

ADDITIONAL CONTEXT RETRIEVED TO RESOLVE THIS:
{gap_fill_context}

Based on this additional context, which claim is more accurate?

Output ONLY a JSON object:
{{
  "verdict": "claim_a_correct | claim_b_correct | both_partially_correct | still_unresolved",
  "winning_claim_id": "BUG-003 or ARCH-001 or null",
  "resolved_claim_text": "final accurate description of the issue",
  "confidence": 0.0-1.0,
  "reasoning": "one sentence explaining the verdict"
}}"""

    messages = [
        {"role": "system", "content": CONFLICT_RESOLVER_SYSTEM},
        {"role": "user",   "content": prompt},
    ]

    console.print(f"  [dim]Resolving conflict: {conflict.get('claim_id_a')} vs {conflict.get('claim_id_b')}...[/dim]")
    start = time.time()
    raw = call_model(model, messages, config, max_tokens=512)
    elapsed = time.time() - start
    console.print(f"  [dim]Conflict resolved in {elapsed:.1f}s[/dim]")

    if not raw:
        return {**conflict, "resolution": "still_unresolved", "resolution_confidence": 0.0}

    # extract JSON
    parsed = _extract_json(raw)
    if isinstance(parsed, dict):
        return {
            **conflict,
            "resolution":            parsed.get("verdict", "still_unresolved"),
            "winning_claim_id":      parsed.get("winning_claim_id"),
            "resolved_claim_text":   parsed.get("resolved_claim_text", ""),
            "resolution_confidence": parsed.get("confidence", 0.5),
            "resolution_reasoning":  parsed.get("reasoning", ""),
        }

    return {**conflict, "resolution": "still_unresolved", "resolution_confidence": 0.0}


# ── JSON extraction ───────────────────────────────────────────────────────────

def _extract_json(text: str) -> Optional[dict]:
    if not text:
        return None
    try:
        return json.loads(text.strip())
    except Exception:
        pass
    for marker in ["```json", "```"]:
        if marker in text:
            parts = text.split(marker)
            for part in parts:
                part = part.strip().rstrip("`").strip()
                if part:
                    try:
                        return json.loads(part)
                    except Exception:
                        continue
    start = text.find("{")
    end   = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end+1])
        except Exception:
            pass
    return None


# ── Main mediator ─────────────────────────────────────────────────────────────

def run_mediator(
    team_results: dict,
    question: str,
    index_meta: dict,
    config: dict,
) -> dict:
    """
    Main Phase 4 entry point.
    Takes all team evidence packages, finds conflicts and agreements.
    Returns mediation result dict.
    """
    from phases.phase3_teams import call_model

    model        = config.get("mediator", {}).get("model", "gemini-2.0-flash")
    project_path = index_meta.get("project_path", ".")

    # collect all evidence packages across teams
    all_packages = []
    for team_name, result in team_results.items():
        for pkg in result.get("evidence_packages", []):
            pkg["_team"] = team_name  # tag with source team
            all_packages.append(pkg)

    console.print(Panel(
        f"[bold cyan]Phase 4: Mediator[/bold cyan]\n"
        f"Model:    [green]{model}[/green]\n"
        f"Packages: [cyan]{len(all_packages)}[/cyan] from "
        f"[cyan]{len(team_results)}[/cyan] team(s)",
        expand=False
    ))

    if not all_packages:
        console.print("[yellow]No evidence packages to mediate.[/yellow]")
        return {
            "agreements": [],
            "conflicts":  [],
            "unresolved": [],
            "resolved_conflicts": [],
            "summary": "No findings were produced by any team.",
            "all_packages": [],
        }

    # if only one team, skip conflict detection (nothing to conflict with)
    if len(team_results) == 1:
        console.print("[dim]Single team — skipping conflict detection, all findings go to unresolved.[/dim]")
        team_name = list(team_results.keys())[0]
        unresolved = []
        for pkg in all_packages:
            unresolved.append({
                "claim_id":   pkg.get("claim_id", ""),
                "claim_text": pkg.get("claim_text", ""),
                "evidence":   pkg.get("evidence", ""),
                "team":       team_name,
                "confidence": pkg.get("confidence_algorithmic", 0.6),
                "severity":   pkg.get("severity", "medium"),
                "reason":     "single team analysis",
            })
        mediation = {
            "agreements":        [],
            "conflicts":         [],
            "unresolved":        _enrich_unresolved_from_source(unresolved, all_packages),
            "resolved_conflicts": [],
            "summary":           f"Single team ({team_name}) produced {len(unresolved)} findings.",
            "all_packages":      all_packages,
        }
        _print_mediation_summary(mediation)
        console.print(f"\n[bold green]✓ Phase 4 complete.[/bold green]\n")
        return mediation

    # ── call mediator model ───────────────────────────────────────────────────
    # send compact package list (not full bundles)
    compact_packages = []
    for pkg in all_packages:
        compact_packages.append({
            "claim_id":   pkg.get("claim_id", ""),
            "claim_text": pkg.get("claim_text", "")[:150],
            "evidence":   pkg.get("evidence", ""),
            "team":       pkg.get("_team", ""),
            "severity":   pkg.get("severity", "medium"),
            "confidence": pkg.get("confidence_algorithmic", 0.5),
        })

    packages_json = json.dumps(compact_packages, indent=2)

    prompt = MEDIATOR_PROMPT.format(packages_json=packages_json)
    messages = [
        {"role": "system", "content": MEDIATOR_SYSTEM},
        {"role": "user",   "content": prompt},
    ]

    console.print(f"  [dim]Calling mediator ({model})...[/dim]")
    start = time.time()
    raw = call_model(model, messages, config, max_tokens=2048)
    elapsed = time.time() - start
    console.print(f"  [dim]Mediator done in {elapsed:.1f}s[/dim]")

    # ── parse mediator output ─────────────────────────────────────────────────
    mediation = None
    if raw:
        mediation = _extract_json(raw)

    if not isinstance(mediation, dict):
        console.print("[yellow]Mediator output unparseable — treating all as unresolved[/yellow]")
        mediation = {
            "agreements": [],
            "conflicts":  [],
            "unresolved": [
                {
                    "claim_id":   pkg.get("claim_id", ""),
                    "claim_text": pkg.get("claim_text", ""),
                    "evidence":   pkg.get("evidence", ""),
                    "team":       pkg.get("_team", ""),
                    "confidence": pkg.get("confidence_algorithmic", 0.5),
                    "severity":   pkg.get("severity", "medium"),
                    "reason":     "mediator parse failure",
                }
                for pkg in all_packages
            ],
            "summary": "Mediation failed — all findings preserved as unresolved.",
        }

    mediation.setdefault("agreements", [])
    mediation.setdefault("conflicts",  [])
    mediation.setdefault("unresolved", [])
    mediation.setdefault("summary",    "")
    mediation["all_packages"] = all_packages

    # ── enrich agreements with real root_cause data (or tag unverified) ──────
    # mediator's own schema never carries root_cause forward -- without this,
    # agreements have zero signal for the Answer Writer to check, and it will
    # invent detail to satisfy the "reproduce in full" instruction.
    mediation["agreements"] = _enrich_agreements_from_source(mediation["agreements"], all_packages)
    mediation["unresolved"] = _enrich_unresolved_from_source(mediation["unresolved"], all_packages)

    # ── gap-fill retrieval for conflicts ──────────────────────────────────────
    resolved_conflicts = []
    if mediation["conflicts"]:
        console.print(f"\n  [cyan]{len(mediation['conflicts'])} conflict(s) detected — fetching missing context...[/cyan]")

        for conflict in mediation["conflicts"]:
            missing_files = conflict.get("missing_files", [])
            if missing_files:
                console.print(f"  [dim]Fetching: {missing_files}[/dim]")
                gap_context = fetch_file_chunks(missing_files, project_path)
            else:
                gap_context = "No additional files identified to resolve this conflict."

            resolved = resolve_conflict(conflict, gap_context, config)
            resolved_conflicts.append(resolved)

            status = resolved.get("resolution", "still_unresolved")
            color  = "green" if "correct" in status else "yellow"
            console.print(f"  [{color}]→ {status}[/{color}]")
    else:
        console.print("  [dim]No conflicts detected between teams.[/dim]")

    mediation["resolved_conflicts"] = _enrich_resolved_conflicts_from_source(resolved_conflicts, all_packages)

    # ── summary table ─────────────────────────────────────────────────────────
    _print_mediation_summary(mediation)
    console.print(f"\n  Summary: [dim]{mediation.get('summary', '')}[/dim]")
    console.print(f"\n[bold green]✓ Phase 4 complete.[/bold green]\n")
    return mediation


def _print_mediation_summary(mediation: dict):
    table = Table(title="Phase 4: Mediation Summary", show_header=True)
    table.add_column("Category",  style="cyan")
    table.add_column("Count",     justify="right")
    table.add_column("Details",   style="dim")

    agreements = mediation.get("agreements", [])
    conflicts  = mediation.get("conflicts",  [])
    unresolved = mediation.get("unresolved", [])
    resolved   = mediation.get("resolved_conflicts", [])

    table.add_row(
        "Agreements",
        str(len(agreements)),
        ", ".join(a.get("claim_text", "")[:40] for a in agreements[:2]) or "none",
    )
    table.add_row(
        "Conflicts",
        str(len(conflicts)),
        ", ".join(
            f"{c.get('claim_id_a','?')} vs {c.get('claim_id_b','?')}"
            for c in conflicts[:2]
        ) or "none",
    )
    table.add_row(
        "Resolved conflicts",
        str(len([r for r in resolved if "correct" in r.get("resolution","")])),
        ", ".join(r.get("resolution","") for r in resolved[:2]) or "none",
    )
    table.add_row(
        "Unresolved",
        str(len(unresolved)),
        ", ".join(u.get("claim_id","") for u in unresolved[:3]) or "none",
    )
    console.print(table)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from core.config_loader import load_config
    from phases.phase0_indexer import run_indexer
    from phases.phase1_planner import run_planner
    from phases.phase2_retrieval import run_retrieval
    from phases.phase3_teams import run_teams

    if len(sys.argv) < 3:
        print("Usage: python phase4_mediator.py <project_path> <question>")
        sys.exit(1)

    project_path = sys.argv[1]
    question     = sys.argv[2]

    cfg        = load_config()
    index_meta = run_indexer(project_path, cfg)
    plan       = run_planner(question, index_meta, cfg)
    retrieval  = run_retrieval(plan, index_meta, cfg)
    teams      = run_teams(plan, retrieval, question, cfg, index_meta)
    mediation  = run_mediator(teams, question, index_meta, cfg)

    print("\nMediation result:")
    print(f"  Agreements:  {len(mediation['agreements'])}")
    print(f"  Conflicts:   {len(mediation['conflicts'])}")
    print(f"  Unresolved:  {len(mediation['unresolved'])}")
    print(f"  Summary: {mediation.get('summary','')}")