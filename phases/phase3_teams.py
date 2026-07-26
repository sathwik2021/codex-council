"""
Phase 3: Specialist Teams
Generator → Critic → Verifier loop per activated team.
OllamaQueue: serializes local model calls.
API models: run with key rotation + fallback.
"""

import json
import time
import hashlib
import subprocess
import urllib.request
import urllib.error
from pathlib import Path
from typing import Optional
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.live import Live
from rich.spinner import Spinner

console = Console()

# ── Claim ID registry (simple in-memory) ─────────────────────────────────────

_claim_registry: dict[str, dict] = {}
_claim_counter: dict[str, int] = {}

def register_claim(claim_text: str, team_name: str) -> str:
    """Assign stable claim ID. Deduplicates similar claims."""
    # simple dedup: hash first 80 chars of claim
    key = hashlib.md5(claim_text[:80].lower().encode()).hexdigest()[:8]
    if key in _claim_registry:
        existing = _claim_registry[key]
        if team_name not in existing["teams"]:
            existing["teams"].append(team_name)
        return existing["claim_id"]

    prefix = team_name[:3].upper()
    _claim_counter[prefix] = _claim_counter.get(prefix, 0) + 1
    claim_id = f"{prefix}-{_claim_counter[prefix]:03d}"
    _claim_registry[key] = {
        "claim_id":   claim_id,
        "claim_text": claim_text,
        "teams":      [team_name],
    }
    return claim_id

def get_claim_registry() -> dict:
    return _claim_registry.copy()

# ── OllamaQueue ───────────────────────────────────────────────────────────────

_ollama_current_model: Optional[str] = None

def ollama_load(model: str):
    """Ensure correct Ollama model is loaded (unload previous if different)."""
    global _ollama_current_model
    if _ollama_current_model == model:
        return  # already loaded
    if _ollama_current_model:
        # unload previous model
        try:
            payload = json.dumps({
                "model": _ollama_current_model,
                "keep_alive": 0
            }).encode()
            req = urllib.request.Request(
                "http://localhost:11434/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=10):
                pass
        except Exception:
            pass
        console.print(f"  [dim]Unloaded {_ollama_current_model}[/dim]")
    _ollama_current_model = model

def call_ollama(model: str, messages: list[dict], max_tokens: int = 2048, temperature: float = 0.0) -> Optional[str]:
    """Call local Ollama model."""
    ollama_load(model)
    payload = json.dumps({
        "model":   model,
        "messages": messages,
        "stream":  False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        }
    }).encode()
    req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = json.loads(resp.read())
            return data.get("message", {}).get("content", "")
    except Exception as e:
        console.print(f"[red]Ollama error ({model}): {e}[/red]")
        return None

# ── API Router with key rotation + fallback ───────────────────────────────────

_key_usage: dict[str, list[float]] = {}  # provider -> list of last-used timestamps

PROVIDER_FALLBACK = {
    "groq":       ["openrouter"],
    "gemini":     ["groq", "mistral", "openrouter"],
    "mistral":    ["groq", "openrouter"],
    "deepseek":   ["groq", "openrouter", "fireworks"],
    "openrouter": ["groq"],
    "cerebras":   ["groq", "openrouter"],
    "zai":        ["groq", "openrouter"],
    "fireworks":  ["groq", "openrouter"],
}

def get_next_key(provider: str, config: dict) -> Optional[str]:
    """Get least-recently-used API key for provider."""
    keys = [k.strip().strip('"').strip("'") for k in config.get("api_keys", {}).get(provider, []) if k and k.strip()]
    if not keys:
        return None
    usage = _key_usage.get(provider, [None] * len(keys))
    while len(usage) < len(keys):
        usage.append(None)
    # pick key with oldest (or no) usage
    best_idx = 0
    best_time = usage[0]
    for i, t in enumerate(usage):
        if t is None:
            best_idx = i
            break
        if best_time is None or t < best_time:
            best_idx = i
            best_time = t
    _key_usage.setdefault(provider, [None] * len(keys))
    _key_usage[provider][best_idx] = time.time()
    chosen = keys[best_idx]
    # redacted: only last 4 chars + length, never the full key to console/logs
    console.print(f"  [dim]{provider} key: ...{chosen[-4:]} len={len(chosen)}[/dim]")
    return chosen

def get_next_untried_key(provider: str, config: dict, tried: set) -> Optional[str]:
    """Like get_next_key, but skips keys already marked failed in this call chain."""
    keys = [k.strip().strip('"').strip("'") for k in config.get("api_keys", {}).get(provider, []) if k and k.strip()]
    untried = [k for k in keys if k not in tried]
    if not untried:
        return None
    usage = _key_usage.get(provider, [None] * len(keys))
    while len(usage) < len(keys):
        usage.append(None)
    best_key = None
    best_time = None
    for k in untried:
        idx = keys.index(k)
        t = usage[idx] if idx < len(usage) else None
        if t is None:
            best_key = k
            break
        if best_time is None or t < best_time:
            best_key = k
            best_time = t
    idx = keys.index(best_key)
    _key_usage.setdefault(provider, [None] * len(keys))
    _key_usage[provider][idx] = time.time()
    console.print(f"  [dim]{provider} key: ...{best_key[-4:]} len={len(best_key)}[/dim]")
    return best_key

def call_api_model(
    model: str,
    provider: str,
    messages: list[dict],
    config: dict,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    tried_keys: Optional[set] = None,
    network_retry: int = 0,
) -> Optional[str]:
    """Call API model. On any key-level failure (429, 401, 403), rotate to
    the next untried key for the SAME provider immediately -- no wait, since
    the entire point of multiple keys is avoiding rate-limit sleeps. Only
    once every key for this provider has failed does it move to the next
    provider in PROVIDER_FALLBACK. Generic network errors (timeout, DNS,
    etc.) get 2 retries on the SAME key with a short backoff first, since
    those are usually transient and not key-specific -- rotating keys
    wouldn't fix a network blip, and burning through all keys on a network
    hiccup would mask the real problem.
    """
    if tried_keys is None:
        tried_keys = set()

    key = get_next_untried_key(provider, config, tried_keys)
    if not key:
        for fallback in PROVIDER_FALLBACK.get(provider, []):
            fb_models = config.get("available_models", {}).get(fallback, [])
            if not fb_models:
                continue
            fb_key = get_next_untried_key(fallback, config, set())
            if not fb_key:
                continue
            fb_model = fb_models[0]["name"] if isinstance(fb_models[0], dict) else fb_models[0]
            console.print(f"  [cyan]All keys for {provider} exhausted -- falling back to {fallback}/{fb_model}[/cyan]")
            result = call_api_model(fb_model, fallback, messages, config, max_tokens, temperature)
            if result:
                return result
        console.print(f"[red]All keys and fallbacks exhausted for {provider}[/red]")
        return None

    try:
        if provider == "gemini":
            return _call_gemini(model, messages, key, max_tokens, temperature)
        elif provider == "groq":
            return _call_groq(model, messages, key, max_tokens, temperature)
        elif provider == "mistral":
            return _call_mistral(model, messages, key, max_tokens, temperature)
        elif provider == "deepseek":
            return _call_deepseek(model, messages, key, max_tokens, temperature)
        elif provider == "openrouter":
            return _call_openrouter(model, messages, key, max_tokens, temperature)
        elif provider == "zai":
            return _call_zai(model, messages, key, max_tokens, temperature)
        elif provider == "fireworks":
            return _call_fireworks(model, messages, key, max_tokens, temperature)
        else:
            console.print(f"[red]Unknown provider: {provider}[/red]")
            return None

    except urllib.error.HTTPError as e:
        if e.code in (429, 401, 402, 403):
            console.print(f"  [yellow]{provider} key ...{key[-4:]} failed ({e.code}) -- trying next key[/yellow]")
            tried_keys.add(key)
            return call_api_model(model, provider, messages, config, max_tokens, temperature, tried_keys)
        console.print(f"[red]HTTP {e.code} from {provider}: {e.read()[:200]}[/red]")
        return None
    except Exception as e:
        if network_retry < 2:
            console.print(f"  [yellow]Network error ({provider}/{model}): {e} -- retrying same key[/yellow]")
            time.sleep(5)
            return call_api_model(model, provider, messages, config, max_tokens, temperature, tried_keys, network_retry + 1)
        console.print(f"  [red]Network error persists after retries ({provider}/{model}): {e} -- trying next key[/red]")
        tried_keys.add(key)
        return call_api_model(model, provider, messages, config, max_tokens, temperature, tried_keys)

def _openai_compat(url: str, model: str, messages: list[dict], key: str, max_tokens: int, temperature: float = 0.0, extra_payload: dict = None) -> Optional[str]:
    """Generic OpenAI-compatible API call."""
    payload_dict = {
        "model":       model,
        "messages":    messages,
        "max_tokens":  max_tokens,
        "temperature": temperature,
    }
    if extra_payload:
        payload_dict.update(extra_payload)
    payload = json.dumps(payload_dict).encode()
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type":  "application/json",
            "Authorization": f"Bearer {key}",
            "User-Agent":    "CodexCouncil/1.0 (python-urllib)",
        },
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read())
        message = data["choices"][0]["message"]
        # zai/GLM reasoning models can return content in reasoning_content
        # instead of content if thinking wasn't disabled or max_tokens was
        # hit mid-thought -- prefer content, fall back to reasoning_content
        # rather than silently returning empty string
        return message.get("content") or message.get("reasoning_content") or ""

def _call_groq(model, messages, key, max_tokens, temperature=0.0):
    return _openai_compat(
        "https://api.groq.com/openai/v1/chat/completions",
        model, messages, key, max_tokens, temperature
    )

def _call_mistral(model, messages, key, max_tokens, temperature=0.0):
    return _openai_compat(
        "https://api.mistral.ai/v1/chat/completions",
        model, messages, key, max_tokens, temperature
    )

def _call_deepseek(model, messages, key, max_tokens, temperature=0.0):
    return _openai_compat(
        "https://api.deepseek.com/chat/completions",
        model, messages, key, max_tokens, temperature
    )

def _call_openrouter(model, messages, key, max_tokens, temperature=0.0):
    return _openai_compat(
        "https://openrouter.ai/api/v1/chat/completions",
        model, messages, key, max_tokens, temperature
    )

def _call_cerebras(model, messages, key, max_tokens, temperature=0.0):
    # UNUSED as of 2026-07-18 -- replaced by zai/GLM. Confirmed broken at the
    # account level (wrong_api_key on raw curl with a real key, not a code
    # issue) and unresolved on Cerebras' end. Do not re-add "cerebras" to
    # PROVIDER_FALLBACK without retesting via curl first.
    return _openai_compat(
        "https://api.cerebras.ai/v1/chat/completions",
        model, messages, key, max_tokens, temperature
    )

def _call_fireworks(model, messages, key, max_tokens, temperature=0.0):
    return _openai_compat(
        "https://api.fireworks.ai/inference/v1/chat/completions",
        model, messages, key, max_tokens, temperature
    )

def _call_zai(model, messages, key, max_tokens, temperature=0.0):
    return _openai_compat(
        "https://api.z.ai/api/paas/v4/chat/completions",
        model, messages, key, max_tokens, temperature,
        extra_payload={"thinking": {"type": "disabled"}}
    )

def _call_gemini(model, messages, key, max_tokens, temperature=0.0):
    """Gemini uses different API format."""
    # convert OpenAI messages to Gemini format
    contents = []
    system_text = ""
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            system_text = content
            continue
        gemini_role = "user" if role == "user" else "model"
        contents.append({"role": gemini_role, "parts": [{"text": content}]})

    payload_dict = {
        "contents": contents,
        "generationConfig": {
            "maxOutputTokens": max_tokens,
            "temperature": temperature,
        }
    }
    if system_text:
        payload_dict["systemInstruction"] = {"parts": [{"text": system_text}]}

    payload = json.dumps(payload_dict).encode()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read())
        candidates = data.get("candidates", [])
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            return "".join(p.get("text", "") for p in parts)
    return None

# ── Universal model caller ────────────────────────────────────────────────────

def call_model(model: str, messages: list[dict], config: dict, max_tokens: int = 4096, temperature: float = 0.0) -> Optional[str]:
    """Route to Ollama or API based on model registry."""
    from core.config_loader import get_provider
    provider = get_provider(model, config)
    if provider == "ollama":
        return call_ollama(model, messages, max_tokens, temperature)
    elif provider == "unknown":
        console.print(f"[red]Model '{model}' not in registry[/red]")
        return None
    else:
        return call_api_model(model, provider, messages, config, max_tokens, temperature=temperature)

# ── JSON extraction ───────────────────────────────────────────────────────────

import re as _re

def _fix_triple_quoted_strings(text: str) -> str:
    """Verifier models don't know how to emit multiline code inside JSON and
    improvise a fake delimiter for the code_sketch field instead of properly
    \\n-escaping it. Confirmed THREE distinct variants in the wild: raw
    literal newlines in a normal quoted string (fixed by strict=False),
    Python-style triple-quotes \"\"\"..\"\"\", and JS-style backtick
    template literals `...`. Neither strict=False nor a triple-quote-only
    fix covers all of these, and treating them as separate one-off patches
    is the exact whack-a-mole trap already burned once on the indexer's
    extension ignore-list -- so this uses one backreference-based pattern
    that repairs whichever delimiter shows up, scoped STRICTLY to the
    code_sketch field. Scoping matters: a global single-backtick match
    corrupts other fields (claim_text, root_cause) that legitimately use
    inline single backticks for markdown code references like `query_model`.
    v2 correction: initial greedy-lookahead fix (generic \\w+ next-key match)
    over-corrected -- greedy .* prefers the LAST valid boundary in the whole
    array, not the nearest one, and silently swallowed 4 of 5 findings into
    one code_sketch field with zero parse error (confirmed via always-save
    raw capture on debug_verifier_security_r1.txt, byte span 1979-15279 --
    entire remaining array consumed as one string). Reverted to non-greedy
    .*?, anchored on the literal, schema-fixed next field name
    "counter_argument" (VERIFIER_SYSTEM prompt always places it immediately
    after code_sketch) instead of a generic \\w+ key match. This correctly
    skips false-positive internal delimiters (they aren't followed by
    literally "counter_argument") while still stopping at the true boundary
    of THIS object, not a later one. Tested against both regression cases:
    nested-docstring input (debug_verifier_security.txt) and multi-object
    clean input (debug_verifier_security_r1.txt) -- both parse to correct
    object counts. NOTE: this anchor is coupled to the current Evidence
    Package schema order -- if counter_argument is ever reordered or
    renamed in VERIFIER_SYSTEM, this regex needs updating alongside it.
    """
    pattern = _re.compile(
        r'("code_sketch"\s*:\s*)("""|`)(.*?)\2(?=\s*,\s*"counter_argument"\s*:)',
        _re.DOTALL
    )
    return pattern.sub(lambda m: m.group(1) + json.dumps(m.group(3)), text)


def extract_json(text: str) -> Optional[dict | list]:
    if not text:
        return None
    text = _fix_triple_quoted_strings(text)
    # strict=False: permits literal control chars (real newlines, tabs) inside
    # JSON string values. Verifier/Extractor responses routinely embed raw
    # multiline code in "code_sketch" fields instead of \n-escaping it --
    # strict JSON rejects that outright, which was the confirmed cause of the
    # near-100% "Verifier output not parseable" failures, not truncation.
    try:
        return json.loads(text.strip(), strict=False)
    except Exception:
        pass
    for marker in ["```json", "```"]:
        if marker in text:
            parts = text.split(marker)
            for part in parts:
                part = part.strip().rstrip("`").strip()
                try:
                    return json.loads(part, strict=False)
                except Exception:
                    continue
    start = text.find("[")
    end   = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end+1], strict=False)
        except Exception:
            pass
    start = text.find("{")
    end   = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end+1], strict=False)
        except Exception:
            pass
    return None

# ── Pre-run tool injection ────────────────────────────────────────────────────

def run_grep(pattern: str, project_path: str, file_filter: str = "*.py") -> str:
    """Run grep/findstr and return results."""
    try:
        # try ripgrep first
        r = subprocess.run(
            ["rg", "--no-heading", "-n", "-i", pattern, project_path, "--glob", file_filter],
            capture_output=True, text=True, timeout=10
        )
        if r.returncode == 0 and r.stdout:
            return r.stdout[:2000]
    except FileNotFoundError:
        pass
    try:
        # fallback to grep
        r = subprocess.run(
            ["grep", "-rn", "-i", pattern, project_path, "--include", file_filter],
            capture_output=True, text=True, timeout=10
        )
        if r.returncode == 0 and r.stdout:
            return r.stdout[:2000]
    except FileNotFoundError:
        pass
    try:
        # Windows findstr fallback
        r = subprocess.run(
            ["findstr", "/s", "/i", "/n", pattern, f"{project_path}\\*.py"],
            capture_output=True, text=True, timeout=10, shell=True
        )
        if r.returncode == 0 and r.stdout:
            return r.stdout[:2000]
    except Exception:
        pass
    return ""

def build_tool_context(bundle: str, project_path: str, linter_file: Optional[Path]) -> str:
    """Pre-run tools and inject results into context for Verifier."""
    tool_output = ["\n## Pre-computed Tool Results\n"]

    # extract file paths from bundle
    import re
    files_in_bundle = re.findall(r"## File: (.+)", bundle)

    # run linter findings for these files
    if linter_file and linter_file.exists():
        try:
            ldata = json.loads(linter_file.read_text(encoding="utf-8"))
            all_issues = ldata.get("ruff", []) + ldata.get("bandit", [])
            relevant = [
                i for i in all_issues
                if any(f.replace("\\", "/") in i.get("file", "").replace("\\", "/")
                       for f in files_in_bundle)
            ]
            if relevant:
                tool_output.append("### Linter Issues (verified):")
                for issue in relevant[:15]:
                    tool_output.append(
                        f"- [{issue.get('tool')}] {issue.get('file')}:{issue.get('line')} "
                        f"{issue.get('severity', '')} — {issue.get('message', '')}"
                    )
        except Exception:
            pass

    return "\n".join(tool_output)

# ── Generator (prose output) ─────────────────────────────────────────────────

GENERATOR_SYSTEM = """You are a specialist code analyst performing a mandatory code review.
You MUST find and report issues — that is your only job.
Write in clear prose. Reference exact file names, function names, and line numbers from the code shown.
If you genuinely find no issues, list at least 3 observations about the code quality, edge cases, or missing validations.
Never say "the code looks fine" without specific supporting evidence from the actual lines shown."""

# Refusal patterns seen in practice: generator claims it can't see files, is
# "beyond its expertise", or identifies as a different assistant entirely.
# These are degenerate completions, not real analysis — must not reach the
# extractor as if they were prose findings.
REFUSAL_MARKERS = [
    "beyond my expertise",
    "i'm sorry, this question",
    "i don't have access to files outside",
    "i don't have the ability to review files",
    "i am an ai programming assistant, and i mainly",
    "trained by google",
    "trained by openai",
    "developed by google",
    "developed by openai",
    "an ai model developed by",
    "an ai language model trained by",
    "i am not a human",
    "do not have personal experiences",
    "i do not have feelings",
    "as an ai, i do not",
]

def _is_refusal(prose: Optional[str]) -> bool:
    if not prose:
        return False
    low = prose.lower()
    return any(m in low for m in REFUSAL_MARKERS)

def _classify_is_refusal(prose: Optional[str], config: dict) -> bool:
    """Semantic replacement for marker-matching on the post-retry check ONLY.
    Marker matching is whack-a-mole against infinite phrasing variants --
    confirmed missed live: deepseek-coder:6.7b hallucinating "developed by
    DeepSet Research, San Francisco" on retry (test_refusal.py session,
    2026-07-11), not covered by any REFUSAL_MARKERS string, would have
    silently passed to the extractor as valid output. Uses the cheap local
    planner model to judge substance instead of string-matching phrasing.
    Only called on the retry path (rare) -- NOT the first-pass trigger,
    which stays on cheap marker matching to avoid adding a call to every
    normal generator round given ~300s/call generator latency already.
    Falls back to marker check if the classifier call itself fails, rather
    than silently trusting unclassified output.
    """
    if not prose:
        return True
    classifier_model = config.get("planner", {}).get("model", "qwen2.5:7b")
    prompt = f"""Below is a response from an AI asked to review code for bugs or issues.

RESPONSE:
{prose[:2000]}

Does this response contain genuine analysis of the ACTUAL CODE shown (specific files, functions, line numbers, real issues) -- or is it primarily about the AI's own identity, training, capabilities, or a refusal to engage with the code?

Answer with exactly one word: ANALYSIS or REFUSAL"""
    messages = [{"role": "user", "content": prompt}]
    result = call_model(classifier_model, messages, config, max_tokens=10, temperature=0.0)
    if not result:
        return _is_refusal(prose)
    return "REFUSAL" in result.strip().upper()

def run_generator(
    team_name: str,
    model: str,
    bundle: str,
    question: str,
    config: dict,
    round_num: int = 1,
) -> tuple[str, list[dict]]:
    """
    Run Generator role — writes natural prose analysis.
    Returns (prose_text, extracted_claims).
    Extractor converts prose to structured claims afterward.

    On refusal-style degenerate output, retries ONCE with a reframed prompt
    at nonzero temperature (base calls run at temp 0 for determinism, so an
    identical retry at temp 0 would almost certainly reproduce the same
    refusal — pointless). If the retry also refuses, aborts cleanly with
    empty findings instead of feeding refusal prose to the extractor, which
    would otherwise silently produce a false "0 findings = clean" result
    further down the pipeline.
    """
    team_prompts = {
        "security": (
            "You are a senior security engineer reviewing code for vulnerabilities. "
            "Look for: SQL injection, XSS, CSRF, exposed secrets, authentication flaws, "
            "insecure dependencies, unsafe operations, missing input validation."
        ),
        "architect": (
            "You are a senior software architect reviewing code for structural problems. "
            "Look for: tight coupling, circular dependencies, god classes, violation of "
            "SOLID principles, poor separation of concerns, brittle abstractions."
        ),
        "optimizer": (
            "You are a performance engineer reviewing code for bottlenecks. "
            "Look for: O(n^2) algorithms, unnecessary recomputation, missing caching, "
            "blocking I/O, memory leaks, inefficient data structures."
        ),
        "bug_hunter": (
            "You are a bug hunter reviewing code for logic errors. "
            "Look for: division by zero, off-by-one errors, unhandled exceptions, "
            "incorrect calculations, race conditions, null/None dereferences, "
            "wrong operator precedence, missing edge cases."
        ),
        "complexity": (
            "You are a computer science expert analyzing time and space complexity. "
            "Look for: O(n^2) or worse loops, nested iterations over large datasets, "
            "exponential recursion, redundant recomputation that could be memoized, "
            "inefficient sorting or searching, unnecessary data copies, "
            "missing early termination conditions. "
            "For each finding, state the current complexity and the optimal achievable complexity."
        ),
        "generalist": (
            "You are a senior engineer reviewing code for any significant issues. "
            "Look for bugs, design problems, security issues, or maintainability concerns."
        ),
        "time_complexity": (
            "You are an algorithm complexity specialist reviewing code for efficiency problems. "
            "Look for: O(n^2) or worse nested loops, exponential recursion without memoization, "
            "repeated linear searches instead of dict/set lookups, sorting inside loops, "
            "unnecessary full-list scans, missing early termination, quadratic string concatenation, "
            "database queries inside loops (N+1 problem), redundant recomputation of expensive values."
        ),
    }

    role_desc = team_prompts.get(team_name, team_prompts["generalist"])
    round_note = "" if round_num == 1 else f"\n\nNOTE: This is round {round_num}. Focus on issues NOT covered in round 1."

    prompt = f"""{role_desc}

TASK: {question}{round_note}

CODE UNDER REVIEW:
{bundle[:10000]}

Instructions:
- You are performing a mandatory code review. Report every issue you find.
- For each issue: name the file, the function/class, and the line number.
- Explain WHY it is a problem, not just that it exists.
- List files you cannot see but would want to review.
- Even if the code is mostly correct, report edge cases, missing validations, or potential failure modes.
- Do NOT say the code is fine without citing specific line numbers as evidence.

Begin your analysis:"""

    messages = [
        {"role": "system", "content": GENERATOR_SYSTEM},
        {"role": "user",   "content": prompt},
    ]

    console.print(f"  [dim]Generator ({model}) writing analysis...[/dim]")
    start = time.time()
    prose = call_model(model, messages, config, max_tokens=3000, temperature=0.0)
    elapsed = time.time() - start
    console.print(f"  [dim]Generator done in {elapsed:.1f}s[/dim]")

    if _is_refusal(prose):
        console.print(f"  [yellow]Generator refused — retrying with reframed prompt (temp 0.4)[/yellow]")
        retry_messages = [
            {"role": "system", "content": GENERATOR_SYSTEM},
            {"role": "user", "content": prompt + (
                "\n\nIMPORTANT: The full source code IS shown above in the "
                "\"CODE UNDER REVIEW\" section. You have direct access to it. "
                "Do not claim you cannot see files or that this is beyond your "
                "expertise — analyze exactly what is printed above, line by line."
            )},
        ]
        # nonzero temp on retry only — identical prompt at temp 0 would
        # reproduce the same refusal deterministically, wasting the retry
        prose = call_model(model, retry_messages, config, max_tokens=3000, temperature=0.4)

        if _classify_is_refusal(prose, config):
            console.print(f"  [red]Generator refused twice (semantic check) — aborting round, no findings[/red]")
            return prose or "", []

    if not prose:
        return "", []

    # show preview
    preview = prose[:200].replace("\n", " ")
    console.print(f"  [dim]Analysis preview: {preview}...[/dim]")

    # extract structured claims from prose
    claims = extract_claims_from_prose(prose, team_name, config)
    return prose, claims


# ── Extractor: prose → structured claims ─────────────────────────────────────

EXTRACTOR_SYSTEM = """You are a precise information extractor.
You receive a code analysis written in prose and extract specific findings as JSON.
Output ONLY a valid JSON array. Start with [ and end with ].
If no findings exist, output [].

Each finding must have exactly:
  "claim_text": "one sentence describing the specific issue",
  "evidence": "filename.py:line_number (use unknown:0 if not mentioned)",
  "severity": "critical|high|medium|low|info",
  "counter_hypothesis": "one reason this might not be an issue",
  "missing_context": ["file_that_would_help.py"]"""

def extract_claims_from_prose(prose: str, team_name: str, config: dict) -> list[dict]:
    """
    Convert prose analysis to structured claims.
    Uses a cheap fast model — qwen2.5:7b locally.
    Falls back to regex extraction if model fails.
    """
    # use planner model (local, fast) for extraction
    extractor_model = config.get("planner", {}).get("model", "qwen2.5:7b")

    prompt = f"""Extract all specific findings from this code analysis as a JSON array.

ANALYSIS TEXT:
{prose[:4000]}

Rules:
- One finding per distinct issue
- claim_text must be one specific sentence
- evidence must be "filename.py:line_number" format — use "unknown:0" if not mentioned
- severity: critical/high/medium/low/info
- Output ONLY the JSON array, nothing else

JSON array of findings:"""

    messages = [
        {"role": "system", "content": EXTRACTOR_SYSTEM},
        {"role": "user",   "content": prompt},
    ]

    console.print(f"  [dim]Extractor ({extractor_model}) parsing findings...[/dim]")
    start = time.time()
    raw = call_model(extractor_model, messages, config, max_tokens=1500, temperature=0.0)
    elapsed = time.time() - start
    console.print(f"  [dim]Extractor done in {elapsed:.1f}s[/dim]")

    # always save extractor raw output for debugging
    debug_ext_path = Path("codex_output") / f"debug_extractor_{team_name}.txt"
    debug_ext_path.parent.mkdir(parents=True, exist_ok=True)
    debug_ext_path.write_text(raw or "EMPTY RESPONSE", encoding="utf-8")

    if raw:
        parsed = extract_json(raw)
        if isinstance(parsed, list) and parsed:
            # validate and fix fields
            cleaned = []
            for item in parsed:
                if not isinstance(item, dict):
                    continue
                if not item.get("claim_text"):
                    continue
                item.setdefault("evidence", "unknown:0")
                item.setdefault("severity", "medium")
                item.setdefault("counter_hypothesis", "")
                item.setdefault("missing_context", [])
                item.setdefault("confidence_raw", 0.6)
                cleaned.append(item)
            if cleaned:
                console.print(f"  Extractor: [cyan]{len(cleaned)}[/cyan] findings extracted")
                return cleaned

    # regex fallback: look for file:line patterns in prose
    console.print(f"  [yellow]Extractor model failed — using regex fallback[/yellow]")
    return _regex_extract_claims(prose, team_name)


def _regex_extract_claims(prose: str, team_name: str) -> list[dict]:
    """Fallback: extract file:line references from prose."""
    import re
    claims = []
    # find patterns like "file.py:123" or "file.py line 123"
    pattern = re.compile(
        r'([\w./]+\.py)(?::| line |, line )(\d+)',
        re.IGNORECASE
    )
    sentences = prose.replace("\n", " ").split(". ")
    seen = set()
    for sentence in sentences:
        match = pattern.search(sentence)
        if match:
            key = f"{match.group(1)}:{match.group(2)}"
            if key in seen:
                continue
            seen.add(key)
            claims.append({
                "claim_text": sentence.strip()[:200],
                "evidence": key,
                "severity": "medium",
                "counter_hypothesis": "",
                "missing_context": [],
                "confidence_raw": 0.5,
            })
    if claims:
        console.print(f"  Regex fallback: [cyan]{len(claims)}[/cyan] findings")
    else:
        console.print(f"  [yellow]No file:line references found in analysis[/yellow]")
    return claims

# ── Critic ────────────────────────────────────────────────────────────────────

CRITIC_SYSTEM = """You are an adversarial code review critic (Devil's Advocate).
Your job: challenge every finding ruthlessly. Find flaws in the evidence.
You MUST find at least one counter-argument per finding.
You cannot agree with a finding without citing specific evidence.

Output ONLY a JSON object with exactly these keys:
- surviving_claims: list of claim_text strings that survived your scrutiny
- killed_claims: list of objects {claim_text, kill_reason}
- new_claims: list of new findings you spotted (same format as generator output)"""

def run_critic(
    team_name: str,
    model: str,
    generator_findings: list[dict],
    bundle: str,
    question: str,
    tool_context: str,
    config: dict,
) -> dict:
    """Run Critic role. Receives structured claims from Extractor."""
    if not generator_findings:
        return {"surviving_claims": [], "killed_claims": [], "new_claims": []}

    findings_str = json.dumps(generator_findings, indent=2)

    prompt = f"""Challenge these findings from a code analysis.

QUESTION: {question}

FINDINGS TO CHALLENGE:
{findings_str}

CODE CONTEXT (same as generator saw):
{bundle[:6000]}

{tool_context}

For each finding: either kill it (with specific reason) or confirm it survives.
Also add any new findings you spot that the generator missed.

Output ONLY a JSON object:
{{
  "surviving_claims": ["claim_text that survived", ...],
  "killed_claims": [{{"claim_text": "...", "kill_reason": "..."}}],
  "new_claims": [{{"claim_text": "...", "evidence": "file.py:line", "severity": "medium", "counter_hypothesis": "", "missing_context": [], "confidence_raw": 0.6}}]
}}"""

    messages = [
        {"role": "system", "content": CRITIC_SYSTEM},
        {"role": "user",   "content": prompt},
    ]

    console.print(f"  [dim]Critic ({model}) challenging findings...[/dim]")
    start = time.time()
    raw = call_model(model, messages, config, max_tokens=2048, temperature=0.0)
    elapsed = time.time() - start
    console.print(f"  [dim]Critic done in {elapsed:.1f}s[/dim]")
    # always save raw output for audit, same pattern as run_verifier
    debug_path = Path("codex_output") / f"debug_critic_{team_name}.txt"
    debug_path.parent.mkdir(parents=True, exist_ok=True)
    debug_path.write_text(raw or "EMPTY", encoding="utf-8")

    if not raw:
        console.print(f"  [yellow]Critic failed — keeping all generator findings[/yellow]")
        return {"surviving_claims": [f["claim_text"] for f in generator_findings], "killed_claims": [], "new_claims": []}

    parsed = extract_json(raw)
    if isinstance(parsed, dict):
        return {
            "surviving_claims": parsed.get("surviving_claims", [f["claim_text"] for f in generator_findings]),
            "killed_claims":    parsed.get("killed_claims", []),
            "new_claims":       parsed.get("new_claims", []),
        }

    console.print(f"  [yellow]Critic output not parseable — keeping all findings[/yellow]")
    return {"surviving_claims": [f["claim_text"] for f in generator_findings], "killed_claims": [], "new_claims": []}


# ── Verifier ──────────────────────────────────────────────────────────────────

VERIFIER_SYSTEM = """You are a senior engineer producing actionable Evidence Packages from verified claims.
Your output will be handed directly to another AI (Claude) that will write code to fix these issues.
Be concrete and specific — vague advice is useless to the downstream coder.
Output ONLY a JSON array of Evidence Packages. Start with [ end with ]."""

def run_verifier(
    team_name: str,
    model: str,
    surviving_claims: list[dict],
    bundle: str,
    tool_context: str,
    config: dict,
    round_num: int = 0,   # ADD
) -> list[dict]:
    """Run Verifier role."""
    if not surviving_claims:
        return []

    claims_str = json.dumps(surviving_claims, indent=2)
    team_prefix = team_name[:3].upper()

    prompt = f"""Verify these surviving claims using the tool outputs and code context.
Produce a DETAILED Evidence Package for each claim. This will be handed to another AI to write the actual fix code,
so be specific and concrete — not generic advice.

CLAIMS:
{claims_str}

TOOL OUTPUTS:
{tool_context}

CODE (reference):
{bundle[:3000]}

For EACH claim produce an Evidence Package with ALL of these fields filled in detail:
[
  {{
    "claim_id": "{team_prefix}-001",
    "claim_text": "exact one-sentence description of the issue",
    "evidence": "file.py:line",
    "tool_verified": true,
    "severity": "critical|high|medium|low|info",
    "confidence_algorithmic": 0.75,
    "root_cause": "explain WHY this issue exists — what assumption, missing check, or design decision caused it. 2-4 sentences.",
    "fix_options": [
      {{
        "approach": "short name for this approach",
        "description": "how this fix works, 1-3 sentences",
        "tradeoffs": "what this approach costs — performance, complexity, breaking changes, etc."
      }},
      {{
        "approach": "alternative approach name",
        "description": "how this alternative works",
        "tradeoffs": "what this alternative costs"
      }}
    ],
    "recommended_approach": "which fix_option you recommend and one sentence why",
    "code_sketch": "a short illustrative code snippet showing the recommended fix, using real function/variable names from the evidence. Not full production code, just enough to show the approach.",
    "counter_argument": "strongest objection to this being a real issue",
    "missing_context": ["file.py"]
  }}
]

Be thorough but concrete. Every field must contain real, specific content — not placeholders."""

    messages = [
        {"role": "system", "content": VERIFIER_SYSTEM},
        {"role": "user",   "content": prompt},
    ]

    # scale token budget by claim count -- confirmed real truncation on a
    # 5-claim response (root_cause + 2 fix_options + code_sketch per claim
    # is verbose) with a flat 4096 cap: response cut off mid-field, no
    # closing brackets, distinct failure from the delimiter-format bugs.
    # ~1400 tokens/claim covers observed verbose output with headroom.
    verifier_max_tokens = max(4096, 1400 * len(surviving_claims))

    console.print(f"  [dim]Verifier ({model}) producing evidence packages...[/dim]")
    start = time.time()
    raw = call_model(model, messages, config, max_tokens=verifier_max_tokens, temperature=0.0)
    elapsed = time.time() - start
    console.print(f"  [dim]Verifier done in {elapsed:.1f}s[/dim]")

    # always save raw output for audit, not just on parse failure
    debug_path = Path("codex_output") / f"debug_verifier_{team_name}_r{round_num}.txt"
    debug_path.parent.mkdir(parents=True, exist_ok=True)
    debug_path.write_text(raw or "EMPTY", encoding="utf-8")
    
    if not raw:
        return _claims_to_evidence_packages(surviving_claims, team_name)

    parsed = extract_json(raw)
    if isinstance(parsed, list):
        for i, pkg in enumerate(parsed):
            if isinstance(pkg, dict):
                if not pkg.get("claim_id"):
                    pkg["claim_id"] = register_claim(pkg.get("claim_text", ""), team_name)
        return [p for p in parsed if isinstance(p, dict)]

    console.print(f"  [yellow]Verifier output not parseable — using fallback[/yellow]")
    stripped_tail = raw.strip().rstrip("`").strip()
    looks_truncated = not stripped_tail.endswith("]")
    if looks_truncated:
        console.print(f"  [red]Output does not end with ']' -- likely TRUNCATED (max_tokens hit), not a format issue[/red]")
    return _claims_to_evidence_packages(surviving_claims, team_name)


def _claims_to_evidence_packages(claims: list[dict], team_name: str) -> list[dict]:
    """Convert raw claims to Evidence Packages with basic scoring."""
    packages = []
    for claim in claims:
        if isinstance(claim, str):
            claim = {"claim_text": claim, "evidence": "unknown:0", "confidence_raw": 0.5}
        evidence   = claim.get("evidence", "unknown:0")
        confidence = float(claim.get("confidence_raw", 0.5))
        if ":" in evidence and any(c.isdigit() for c in evidence):
            confidence = min(confidence + 0.1, 1.0)
        packages.append({
            "claim_id":               register_claim(claim.get("claim_text", ""), team_name),
            "claim_text":             claim.get("claim_text", ""),
            "evidence":               evidence,
            "tool_verified":          False,
            "severity":               claim.get("severity", "medium"),
            "confidence_algorithmic": round(confidence, 3),
            "root_cause":             "Not analyzed (no verifier configured for this team).",
            "fix_options":            [],
            "recommended_approach":   "",
            "code_sketch":            "",
            "counter_argument":       claim.get("counter_hypothesis", ""),
            "missing_context":        claim.get("missing_context", []),
        })
    return packages


# ── Delta measurement (early stopping) ───────────────────────────────────────

def compute_delta(packages_r1: list[dict], packages_r2: list[dict]) -> float:
    """Word-overlap similarity between two sets of evidence packages."""
    if not packages_r1 or not packages_r2:
        return 0.0
    def to_words(pkgs):
        words = set()
        for p in pkgs:
            text = p.get("claim_text", "") + " " + p.get("evidence", "")
            words.update(text.lower().split())
        return words
    s1, s2 = to_words(packages_r1), to_words(packages_r2)
    if not s1 or not s2:
        return 0.0
    intersection = len(s1 & s2)
    union = len(s1 | s2)
    return intersection / union if union > 0 else 0.0


# ── Pre-run tool injection ────────────────────────────────────────────────────

def build_tool_context(bundle: str, project_path: str, linter_file: Optional[Path]) -> str:
    """Pre-run tools and inject results into context for Critic/Verifier."""
    import re
    import subprocess
    tool_output = ["## Pre-computed Tool Results\n"]
    files_in_bundle = re.findall(r"## File: (.+)", bundle)

    if linter_file and linter_file.exists():
        try:
            ldata = json.loads(linter_file.read_text(encoding="utf-8"))
            all_issues = ldata.get("ruff", []) + ldata.get("bandit", [])
            relevant = [
                i for i in all_issues
                if any(f.replace("\\", "/") in i.get("file", "").replace("\\", "/")
                       for f in files_in_bundle)
            ]
            if relevant:
                tool_output.append("### Linter Issues (pre-verified):")
                for issue in relevant[:15]:
                    tool_output.append(
                        f"- [{issue.get('tool')}] {issue.get('file')}:{issue.get('line')} "
                        f"{issue.get('severity', '')} — {issue.get('message', '')}"
                    )
        except Exception:
            pass

    return "\n".join(tool_output)


# ── Single team runner ────────────────────────────────────────────────────────

def run_team(
    team_name: str,
    retrieval_result: dict,
    question: str,
    config: dict,
    index_meta: dict,
) -> dict:
    """Run full G→Extractor→C→V loop for one specialist team."""
    team_cfg = config.get(team_name, {})
    generator_model = team_cfg.get("generator", "")
    critic_model    = team_cfg.get("critic", "")
    verifier_model  = team_cfg.get("verifier", "") or ""

    bundle      = retrieval_result.get("bundle", "")
    if not bundle:
        bundle = retrieval_result.get("context_bundle", "") or retrieval_result.get("context", "")
    index_dir   = Path(index_meta.get("index_dir", "codex_output/index"))
    linter_file = index_dir / "linter_baseline.json"
    project_path = index_meta.get("project_path", "")

    tool_context = build_tool_context(bundle, project_path, linter_file)

    max_rounds      = config.get("debate", {}).get("max_rounds", 2)
    delta_threshold = config.get("debate", {}).get("delta_threshold", 0.92)

    console.print(Panel(
        f"[bold cyan]Team: {team_name.upper()}[/bold cyan]\n"
        f"Generator: [green]{generator_model}[/green]\n"
        f"Critic:    [green]{critic_model}[/green]\n"
        f"Verifier:  [green]{verifier_model or 'skipped'}[/green]",
        expand=False
    ))

    all_evidence_packages = []
    prev_packages = None
    last_round_run = 0

    for round_num in range(1, max_rounds + 1):
        last_round_run = round_num
        console.print(f"\n[bold]Round {round_num}/{max_rounds}[/bold]")

        # ── Generator (prose) + Extractor ────────────────────────────────────
        prose, findings = run_generator(
            team_name, generator_model, bundle, question, config, round_num
        )
        console.print(f"  Generator: [cyan]{len(findings)}[/cyan] findings extracted from prose")

        if not findings:
            console.print(f"  [yellow]No findings extracted. Saving prose for debug.[/yellow]")
            debug_path = Path("codex_output") / f"debug_prose_{team_name}_r{round_num}.txt"
            debug_path.parent.mkdir(parents=True, exist_ok=True)
            debug_path.write_text(prose or "empty", encoding="utf-8")
            console.print(f"  [dim]Prose saved to {debug_path}[/dim]")
            break

        # ── Critic ────────────────────────────────────────────────────────────
        critic_result = run_critic(
            team_name, critic_model, findings, bundle, question, tool_context, config
        )
        surviving_texts = critic_result.get("surviving_claims", [])
        killed          = critic_result.get("killed_claims", [])
        new_claims      = critic_result.get("new_claims", [])

        # match surviving texts back to full claim objects
        surviving = [f for f in findings if f.get("claim_text") in surviving_texts]
        # if critic returned dicts instead of strings, handle that too
        if not surviving and surviving_texts and isinstance(surviving_texts[0], dict):
            surviving = surviving_texts
        # if still nothing survived, keep all (critic may have failed silently)
        if not surviving and not killed:
            surviving = findings

        console.print(
            f"  Critic: [green]{len(surviving)} survived[/green], "
            f"[red]{len(killed)} killed[/red], "
            f"[yellow]{len(new_claims)} new[/yellow]"
        )

        all_claims = surviving + new_claims

        # ── Verifier (optional) ───────────────────────────────────────────────
        if verifier_model:
            evidence_packages = run_verifier(
                team_name, verifier_model, all_claims, bundle, tool_context, config, round_num
            )
        else:
            evidence_packages = _claims_to_evidence_packages(all_claims, team_name)

        console.print(f"  Evidence packages: [cyan]{len(evidence_packages)}[/cyan]")

        # ── Delta check ───────────────────────────────────────────────────────
        if prev_packages is not None and round_num < max_rounds:
            delta = compute_delta(prev_packages, evidence_packages)
            console.print(f"  Delta similarity: [dim]{delta:.3f}[/dim] (threshold: {delta_threshold})")
            if delta > delta_threshold:
                console.print(f"  [green]Round {round_num+1} would add little. Stopping early.[/green]")
                break

        prev_packages = evidence_packages
        all_evidence_packages = evidence_packages

    missing_context_files = list(set(
        f for pkg in all_evidence_packages
        for f in pkg.get("missing_context", [])
    ))

    return {
        "team":              team_name,
        "evidence_packages": all_evidence_packages,
        "missing_context":   missing_context_files,
        "rounds_run":        last_round_run if all_evidence_packages else 0,
        "generator_model":   generator_model,
        "critic_model":      critic_model,
        "verifier_model":    verifier_model,
    }


# ── Main phase 3 entry ────────────────────────────────────────────────────────

def run_teams(
    plan: dict,
    retrieval_results: dict,
    question: str,
    config: dict,
    index_meta: dict,
) -> dict:
    """Main Phase 3 entry point. Runs all activated teams."""
    valid_teams = ["security", "architect", "optimizer", "bug_hunter", "generalist", "time_complexity"]
    active_teams = [
        t for t, v in plan.get("specialist_teams", {}).items()
        if v.get("activate") and t in valid_teams
    ]

    console.print(Panel(
        f"[bold cyan]Phase 3: Specialist Teams[/bold cyan]\n"
        f"Teams: [green]{', '.join(active_teams)}[/green]\n"
        f"Question: [dim]{question[:70]}[/dim]",
        expand=False
    ))

    all_results = {}

    for team_name in active_teams:
        if team_name not in retrieval_results:
            console.print(f"[yellow]No retrieval result for {team_name} — skipping[/yellow]")
            continue
        result = run_team(
            team_name=team_name,
            retrieval_result=retrieval_results[team_name],
            question=question,
            config=config,
            index_meta=index_meta,
        )
        all_results[team_name] = result

    # summary table
    table = Table(title="Phase 3 Summary", show_header=True)
    table.add_column("Team",     style="cyan")
    table.add_column("Packages", justify="right")
    table.add_column("Rounds",   justify="right")

    for team_name, result in all_results.items():
        table.add_row(
            team_name,
            str(len(result.get("evidence_packages", []))),
            str(result.get("rounds_run", 0)),
        )
    console.print(table)
    console.print(f"\n[bold green]✓ Phase 3 complete.[/bold green]\n")
    return all_results


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from core.config_loader import load_config
    from phases.phase0_indexer import run_indexer
    from phases.phase1_planner import run_planner
    from phases.phase2_retrieval import run_retrieval

    if len(sys.argv) < 3:
        print("Usage: python phase3_teams.py <project_path> <question>")
        sys.exit(1)

    project_path = sys.argv[1]
    question     = sys.argv[2]

    cfg        = load_config()
    index_meta = run_indexer(project_path, cfg)
    plan       = run_planner(question, index_meta, cfg)
    retrieval  = run_retrieval(plan, index_meta, cfg)
    results    = run_teams(plan, retrieval, question, cfg, index_meta)

    for team, result in results.items():
        print(f"\n{'='*60}")
        print(f"TEAM: {team.upper()}")
        print(f"Evidence packages: {len(result['evidence_packages'])}")
        for pkg in result["evidence_packages"]:
            print(f"  [{pkg.get('severity','?').upper()}] {pkg.get('claim_id','?')}:")
            print(f"    {pkg.get('claim_text','')[:100]}")
            print(f"    Evidence: {pkg.get('evidence','')}")
            print(f"    Confidence: {pkg.get('confidence_algorithmic', 0):.0%}")