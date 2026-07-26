"""
Phase 3.5: Cross-Team Discussion
Runs after all teams complete their independent G->C->V loop.
Each team receives FULL evidence packages from every other active team
and writes a reaction: agree/disagree, plus any revisions to their own findings.

One round only, hard cap (full-findings sharing already costs significant tokens).
"""

import json
import time
from pathlib import Path
from typing import Optional
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()


DISCUSSION_SYSTEM = """You are a senior engineer on a specialist team participating in a cross-team
code review discussion. You have already completed your own analysis. Now you are reading the
findings from other specialist teams who reviewed the SAME codebase from different angles.

Your job:
1. Review each other team's findings relevant to your domain expertise
2. Agree, disagree, or partially agree with specific reasoning
3. Note if another team's finding changes how you'd assess your own findings
4. Flag any findings from other teams that you believe are incorrect, with evidence why

Be direct and specific. This is a real discussion between engineers, not diplomatic hedging.
Output ONLY valid JSON."""


def build_discussion_prompt(
    team_name: str,
    own_packages: list[dict],
    other_teams_packages: dict[str, list[dict]],
    question: str,
) -> str:
    own_str = json.dumps(own_packages, indent=2)
    others_str = json.dumps(other_teams_packages, indent=2)

    return f"""ORIGINAL QUESTION: {question}

YOUR TEAM ({team_name.upper()}) FINDINGS:
{own_str}

OTHER TEAMS' FINDINGS:
{others_str}

Review the other teams' findings. For each one relevant to your expertise, react to it.
Also note if anything you learned here should change your own findings' severity or recommendation.

Output ONLY a JSON object:
{{
  "reactions": [
    {{
      "target_claim_id": "ARCH-002",
      "target_team": "architect",
      "stance": "agree | disagree | partial_agree",
      "reasoning": "specific technical reasoning, 1-3 sentences",
      "additional_evidence": "any new evidence or context you can add, or empty string"
    }}
  ],
  "own_findings_revisions": [
    {{
      "claim_id": "{team_name[:3].upper()}-001",
      "revision_type": "severity_change | new_context | no_change",
      "revised_severity": "high | medium | low | unchanged",
      "revision_reason": "why this changed based on cross-team input, or empty string if no_change"
    }}
  ],
  "cross_team_observations": "1-3 sentences on patterns you see across teams' findings that neither team alone would have caught"
}}"""


def run_team_discussion(
    team_name: str,
    own_packages: list[dict],
    other_teams_packages: dict[str, list[dict]],
    question: str,
    config: dict,
) -> dict:
    """Run one team's reaction to all other teams' findings."""
    from phases.phase3_teams import call_model, extract_json

    team_cfg = config.get(team_name, {})
    # use the team's critic model for discussion — already tuned for adversarial reasoning
    model = team_cfg.get("critic") or team_cfg.get("generator", "")

    if not model:
        console.print(f"  [yellow]No model available for {team_name} discussion — skipping[/yellow]")
        return {"reactions": [], "own_findings_revisions": [], "cross_team_observations": ""}

    prompt = build_discussion_prompt(team_name, own_packages, other_teams_packages, question)
    messages = [
        {"role": "system", "content": DISCUSSION_SYSTEM},
        {"role": "user",   "content": prompt},
    ]

    console.print(f"  [dim]{team_name} ({model}) reviewing other teams' findings...[/dim]")
    start = time.time()
    raw = call_model(model, messages, config, max_tokens=2500)
    elapsed = time.time() - start
    console.print(f"  [dim]{team_name} discussion done in {elapsed:.1f}s[/dim]")

    if not raw:
        console.print(f"  [yellow]{team_name} discussion call failed[/yellow]")
        return {"reactions": [], "own_findings_revisions": [], "cross_team_observations": ""}

    parsed = extract_json(raw)
    if isinstance(parsed, dict):
        parsed.setdefault("reactions", [])
        parsed.setdefault("own_findings_revisions", [])
        parsed.setdefault("cross_team_observations", "")
        return parsed

    console.print(f"  [yellow]{team_name} discussion output unparseable[/yellow]")
    return {"reactions": [], "own_findings_revisions": [], "cross_team_observations": ""}


def apply_revisions(team_results: dict, discussions: dict) -> dict:
    """Apply severity revisions from cross-team discussion back onto evidence packages."""
    for team_name, discussion in discussions.items():
        revisions = discussion.get("own_findings_revisions", [])
        if not revisions:
            continue
        packages = team_results.get(team_name, {}).get("evidence_packages", [])
        revision_map = {r.get("claim_id"): r for r in revisions if r.get("claim_id")}

        for pkg in packages:
            rev = revision_map.get(pkg.get("claim_id"))
            if rev and rev.get("revision_type") != "no_change":
                pkg["severity_before_discussion"] = pkg.get("severity")
                if rev.get("revised_severity") and rev["revised_severity"] != "unchanged":
                    pkg["severity"] = rev["revised_severity"]
                pkg["cross_team_revision_reason"] = rev.get("revision_reason", "")

    return team_results


def run_cross_team_discussion(
    team_results: dict,
    question: str,
    config: dict,
) -> dict:
    """
    Main Phase 3.5 entry point.
    Returns dict: team_name -> discussion result.
    Mutates team_results in place to apply severity revisions.
    """
    active_teams = [t for t, r in team_results.items() if r.get("evidence_packages")]

    if len(active_teams) < 2:
        console.print(Panel(
            "[bold cyan]Phase 3.5: Cross-Team Discussion[/bold cyan]\n"
            "[dim]Skipped — only one team produced findings, nothing to discuss.[/dim]",
            expand=False
        ))
        return {}

    console.print(Panel(
        f"[bold cyan]Phase 3.5: Cross-Team Discussion[/bold cyan]\n"
        f"Teams: [green]{', '.join(active_teams)}[/green]\n"
        f"Each team reviews every other team's full findings (one round).",
        expand=False
    ))

    all_packages = {
        t: team_results[t].get("evidence_packages", [])
        for t in active_teams
    }

    discussions = {}
    for team_name in active_teams:
        own = all_packages[team_name]
        others = {t: pkgs for t, pkgs in all_packages.items() if t != team_name}
        discussions[team_name] = run_team_discussion(team_name, own, others, question, config)

    # apply severity revisions back onto the original evidence packages
    apply_revisions(team_results, discussions)

    # summary table
    table = Table(title="Phase 3.5 Summary", show_header=True)
    table.add_column("Team",        style="cyan")
    table.add_column("Reactions",   justify="right")
    table.add_column("Revisions",   justify="right")

    for team_name, disc in discussions.items():
        revisions_count = len([
            r for r in disc.get("own_findings_revisions", [])
            if r.get("revision_type") != "no_change"
        ])
        table.add_row(
            team_name,
            str(len(disc.get("reactions", []))),
            str(revisions_count),
        )
    console.print(table)

    for team_name, disc in discussions.items():
        obs = disc.get("cross_team_observations", "")
        if obs:
            console.print(f"  [dim]{team_name}: {obs}[/dim]")

    console.print(f"\n[bold green]✓ Phase 3.5 complete.[/bold green]\n")
    return discussions


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from core.config_loader import load_config
    from phases.phase0_indexer import run_indexer
    from phases.phase1_planner import run_planner
    from phases.phase2_retrieval import run_retrieval
    from phases.phase3_teams import run_teams

    if len(sys.argv) < 3:
        print("Usage: python phase3b_discussion.py <project_path> <question>")
        sys.exit(1)

    project_path = sys.argv[1]
    question     = sys.argv[2]

    cfg        = load_config()
    index_meta = run_indexer(project_path, cfg)
    plan       = run_planner(question, index_meta, cfg)
    retrieval  = run_retrieval(plan, index_meta, cfg)
    teams      = run_teams(plan, retrieval, question, cfg, index_meta)
    discussions = run_cross_team_discussion(teams, question, cfg)

    print(json.dumps(discussions, indent=2))
