"""
CODEX COUNCIL — Main Entry Point
Usage:
    python codex_council.py --path ./myproject --question "find security bugs"
    python codex_council.py --path ./myproject --question "..." --dry-run
    python codex_council.py --path ./myproject --question "..." --reindex
    python codex_council.py --path ./myproject --question "..." --continue sessions/session_xyz.json
"""

import sys
import argparse
from pathlib import Path
from rich.console import Console
from rich.panel import Panel

# add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from core.config_loader import load_config, validate_config
from phases.phase0_indexer import run_indexer

console = Console()


def parse_args():
    parser = argparse.ArgumentParser(
        description="CODEX COUNCIL — Multi-agent code analysis system",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python codex_council.py --path ./myproject --question "find security vulnerabilities"
  python codex_council.py --path ./myproject --question "review architecture" --dry-run
  python codex_council.py --path ./myproject --question "..." --reindex
        """
    )
    parser.add_argument("--path",     required=True,  help="Path to project folder to analyze")
    parser.add_argument("--question", required=False, help="Question or task for the council")
    parser.add_argument("--config",   default="codex_council_config.yaml", help="Path to config file")
    parser.add_argument("--dry-run",  action="store_true", help="Validate config + show what would run, then exit")
    parser.add_argument("--reindex",  action="store_true", help="Force full re-index of project")
    parser.add_argument("--continue", dest="continue_session", metavar="SESSION_FILE",
                        help="Continue a previous session (path to session JSON file)")
    parser.add_argument("--fast",     action="store_true", help="Skip all Verifiers for quick first pass")
    return parser.parse_args()


def main():
    args = parse_args()

    console.print(Panel(
        "[bold cyan]CODEX COUNCIL[/bold cyan]\n"
        "[dim]Multi-agent AI code analysis system[/dim]",
        expand=False
    ))

    # ── Load + validate config ─────────────────────────────────────────────────
    config = load_config(args.config)

    if args.fast:
        # disable all verifiers for fast mode
        for team in ["security", "architect", "optimizer", "bug_hunter", "generalist"]:
            if team in config:
                config[team]["verifier"] = ""
        console.print("[yellow]Fast mode: all Verifiers disabled.[/yellow]")

    valid = validate_config(config, dry_run=args.dry_run)
    if not valid:
        console.print("\n[red]Fix config errors above before running.[/red]")
        sys.exit(1)

    if args.dry_run:
        console.print("\n[green]Dry run complete. No models were called.[/green]")
        sys.exit(0)

    if not args.question and not args.continue_session:
        console.print("[red]--question is required (or --continue for follow-up).[/red]")
        sys.exit(1)

    # ── Phase 0: Index ─────────────────────────────────────────────────────────
    index_meta = run_indexer(args.path, config, force_reindex=args.reindex)

    console.print("\n[bold yellow]Phase 0 complete.[/bold yellow]")
    console.print(f"  Files indexed:  {index_meta['total_files']}")
    console.print(f"  Chunks created: {index_meta['total_chunks']}")
    console.print(f"  Functions found: {index_meta['ast_summary']['functions']}")
    console.print(f"  Classes found:   {index_meta['ast_summary']['classes']}")

    # ── Phases 1-5: Coming in next phases ─────────────────────────────────────
    console.print("\n[dim]Phases 1-5 not yet implemented. "
                  "Run phase0 standalone test above to verify indexing works.[/dim]")


if __name__ == "__main__":
    main()
