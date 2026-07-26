"""
Config loader: reads codex_council_config.yaml, validates all model assignments,
checks API keys exist, verifies Ollama is running.
"""

import sys
import json
import urllib.request
import urllib.error
from pathlib import Path
import yaml
from rich.console import Console

console = Console()

DEFAULT_CONFIG = {
    "api_keys": {},
    "available_models": {
        "ollama":     [],
        "gemini":     [],
        "groq":       [],
        "mistral":    [],
        "deepseek":   [],
        "openrouter": [],
        "cerebras":   [],
        "fireworks":  [],
        "nvidia_nim": [],
    },
    "planner":        {"model": "qwen2.5:7b"},
    "mediator":       {"model": "gemini-2.0-flash"},
    "answer_writer":  {"model": "mistral-large-latest"},
    "state_compressor": {"model": "qwen2.5:7b"},
    "scout":          {"enabled": False, "members": []},
    "security":       {"enabled": False},
    "architect":      {"enabled": False},
    "optimizer":      {"enabled": False},
    "bug_hunter":     {"enabled": False},
    "generalist":     {"enabled": False},
    "retrieval": {
        "embedding_model":     "nomic-embed-text",
        "top_k":               15,
        "confidence_threshold": 0.45,
        "context_budget_ratio": 0.60,
    },
    "debate": {
        "max_rounds":        2,
        "delta_metric":      "cosine_similarity",
        "delta_threshold":   0.92,
    },
    "api": {
        "max_concurrent_per_provider": 2,
    },
    "output": {
        "stream_to_terminal":  True,
        "stream_strategy":     "buffer_parallel_stream_sequential",
        "save_markdown":       True,
        "save_json":           True,
        "output_dir":          "./codex_output",
        "debug_mode":          False,
    },
    "tools": {
        "linter_on_index":     True,
        "sandbox_executor":    False,
        "static_analysis_only": True,
    },
    "continuation": {
        "max_history_entries": 5,
    },
}

# ── Provider detection ─────────────────────────────────────────────────────────

def get_provider(model_name: str, config: dict) -> str:
    """Detect which provider a model belongs to."""
    available = config.get("available_models", {})
    for provider, models in available.items():
        if isinstance(models, list):
            for m in models:
                name = m["name"] if isinstance(m, dict) else m
                if name == model_name:
                    return provider
    return "unknown"

def get_context_window(model_name: str, config: dict) -> int:
    """Get context window size for a model."""
    available = config.get("available_models", {})
    for provider, models in available.items():
        if isinstance(models, list):
            for m in models:
                if isinstance(m, dict) and m.get("name") == model_name:
                    return m.get("context_window", 8000)
    return 8000  # safe fallback

def is_ollama_model(model_name: str, config: dict) -> bool:
    return get_provider(model_name, config) == "ollama"

# ── Validation ────────────────────────────────────────────────────────────────

def validate_model_in_registry(model_name: str, config: dict, role: str) -> bool:
    if not model_name:
        return True  # blank = skip, allowed
    provider = get_provider(model_name, config)
    if provider == "unknown":
        console.print(f"[red]✗ Model '{model_name}' (role: {role}) not found in available_models registry.[/red]")
        console.print(f"  Add it to the correct provider section in your config.")
        return False
    return True

def validate_api_key_exists(model_name: str, config: dict, role: str) -> bool:
    if not model_name:
        return True
    provider = get_provider(model_name, config)
    if provider == "ollama":
        return True  # no API key needed
    keys = config.get("api_keys", {}).get(provider, [])
    if not keys:
        console.print(f"[red]✗ No API keys found for provider '{provider}' "
                      f"(model: {model_name}, role: {role}).[/red]")
        console.print(f"  Add at least one key under api_keys.{provider} in your config.")
        return False
    return True

def check_ollama_running() -> bool:
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=5) as resp:
            return resp.status == 200
    except Exception:
        return False

def check_ollama_model_pulled(model_name: str) -> bool:
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=5) as resp:
            data = json.loads(resp.read())
            pulled = [m["name"].split(":")[0] for m in data.get("models", [])]
            base = model_name.split(":")[0]
            return base in pulled or model_name in [m["name"] for m in data.get("models", [])]
    except Exception:
        return False

# ── Load + validate ───────────────────────────────────────────────────────────

def load_config(config_path: str = "codex_council_config.yaml") -> dict:
    path = Path(config_path)
    if not path.exists():
        console.print(f"[red]Config file not found: {config_path}[/red]")
        console.print("Create codex_council_config.yaml in the current directory.")
        sys.exit(1)

    try:
        with open(path, encoding="utf-8") as f:
            user_config = yaml.safe_load(f) or {}
    except yaml.YAMLError as e:
        console.print(f"[red]Invalid YAML in config: {e}[/red]")
        sys.exit(1)

    # deep merge user config over defaults
    config = _deep_merge(DEFAULT_CONFIG, user_config)
    return config

def _deep_merge(base: dict, override: dict) -> dict:
    result = base.copy()
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result

def validate_config(config: dict, dry_run: bool = False) -> bool:
    """
    Full validation. Returns True if valid, False if errors found.
    On critical errors, exits.
    """
    console.print("\n[bold]Validating configuration...[/bold]")
    errors   = []
    warnings = []

    # ── Check Ollama ──────────────────────────────────────────────────────────
    if not check_ollama_running():
        errors.append("Ollama is not running. Start it with: ollama serve")
    else:
        console.print("  [green]✓[/green] Ollama running")

    # ── Collect all models used ───────────────────────────────────────────────
    models_to_check = []

    orchestration_roles = ["planner", "mediator", "answer_writer", "state_compressor"]
    for role in orchestration_roles:
        m = config.get(role, {}).get("model", "")
        if m:
            models_to_check.append((m, role))

    team_names = ["security", "architect", "optimizer", "bug_hunter", "generalist", "time_complexity"]
    for team in team_names:
        team_cfg = config.get(team, {})
        if not team_cfg.get("enabled", False):
            continue
        for role in ["generator", "critic", "verifier"]:
            m = team_cfg.get(role, "")
            if m:
                models_to_check.append((m, f"{team}.{role}"))

    embed_model = config.get("retrieval", {}).get("embedding_model", "nomic-embed-text")
    models_to_check.append((embed_model, "embedding"))

    # ── Validate each model ───────────────────────────────────────────────────
    ollama_models_needed = []
    for model_name, role in models_to_check:
        if not validate_model_in_registry(model_name, config, role):
            errors.append(f"Model '{model_name}' not in registry (role: {role})")
            continue
        if not validate_api_key_exists(model_name, config, role):
            errors.append(f"No API key for model '{model_name}' (role: {role})")
            continue
        if is_ollama_model(model_name, config):
            ollama_models_needed.append(model_name)
        console.print(f"  [green]✓[/green] {role}: {model_name} ({get_provider(model_name, config)})")

    # ── Check Ollama models pulled ────────────────────────────────────────────
    if check_ollama_running():
        for model_name in set(ollama_models_needed):
            if not check_ollama_model_pulled(model_name):
                warnings.append(f"Ollama model not pulled: {model_name}. Run: ollama pull {model_name}")

    # ── Check output dir writable ─────────────────────────────────────────────
    output_dir = Path(config.get("output", {}).get("output_dir", "./codex_output"))
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        test_file = output_dir / ".write_test"
        test_file.write_text("test")
        test_file.unlink()
        console.print(f"  [green]✓[/green] Output dir writable: {output_dir}")
    except Exception as e:
        errors.append(f"Output dir not writable: {output_dir} — {e}")

    # ── Check at least one team enabled ──────────────────────────────────────
    active_teams = [t for t in team_names if config.get(t, {}).get("enabled", False)]
    if not active_teams:
        warnings.append("No specialist teams enabled. Only planner + synthesizer will run.")
    else:
        console.print(f"  [green]✓[/green] Active teams: {', '.join(active_teams)}")

    # ── Print warnings ────────────────────────────────────────────────────────
    for w in warnings:
        console.print(f"  [yellow]⚠[/yellow] {w}")

    # ── Print errors ──────────────────────────────────────────────────────────
    if errors:
        console.print(f"\n[red bold]✗ {len(errors)} error(s) found:[/red bold]")
        for e in errors:
            console.print(f"  [red]•[/red] {e}")
        return False

    console.print("\n[green bold]✓ Configuration valid.[/green bold]")
    return True


if __name__ == "__main__":
    cfg = load_config()
    ok  = validate_config(cfg)
    if not ok:
        sys.exit(1)
    print(json.dumps(cfg, indent=2, default=str))
