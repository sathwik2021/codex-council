"""
Fugu Ultra pilot — one team, one round, no production config changes.

Runs the EXACT same generator prompt (same GENERATOR_SYSTEM, same bundle,
same team framing) through:
  A) current local generator (deepseek-coder:6.7b via Ollama)
  B) Sakana Fugu Ultra (fugu-ultra-20260615, pinned for reproducibility)

Prints both outputs + full Fugu usage object side by side so you can judge
quality AND real cost (incl. hidden orchestration tokens) before deciding
whether to wire this into codex_council_config.yaml.

Does NOT touch phase3_teams.py or the config file. Read-only pilot.

Usage:
    set SAKANA_API_KEY=your_key_here
    python fugu_pilot.py <path_to_chunks.json> <rel_path_of_file_to_review>

Example:
    python fugu_pilot.py codex_output\\index\\d730b27cb609\\chunks.json backend/openrouter.py
"""

import json
import os
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

# ── Same prompt machinery as phase3_teams.py — copied, not imported, so this
#    pilot has zero dependency on the production pipeline and can't break it ──

GENERATOR_SYSTEM = """You are a specialist code analyst performing a mandatory code review.
You MUST find and report issues — that is your only job.
Write in clear prose. Reference exact file names, function names, and line numbers from the code shown.
If you genuinely find no issues, list at least 3 observations about the code quality, edge cases, or missing validations.
Never say "the code looks fine" without specific supporting evidence from the actual lines shown."""

SECURITY_ROLE = (
    "You are a senior security engineer reviewing code for vulnerabilities. "
    "Look for: SQL injection, XSS, CSRF, exposed secrets, authentication flaws, "
    "insecure dependencies, unsafe operations, missing input validation."
)


def build_prompt(bundle: str, question: str) -> str:
    return f"""{SECURITY_ROLE}

TASK: {question}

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


# ── Load one file's chunks from an existing chunks.json (no re-indexing needed) ──

def load_bundle_for_file(chunks_path: str, rel_path: str) -> str:
    chunks = json.loads(Path(chunks_path).read_text(encoding="utf-8"))
    matches = [c for c in chunks if c.get("rel_path", "").replace("\\", "/") == rel_path.replace("\\", "/")]
    if not matches:
        available = sorted(set(c.get("rel_path", "") for c in chunks))[:20]
        print(f"No chunks found for '{rel_path}'. Sample of available paths:")
        for p in available:
            print(" ", p)
        sys.exit(1)
    matches.sort(key=lambda c: c.get("start_line", 0))
    parts = []
    for c in matches:
        parts.append(f"## File: {c['rel_path']}\n### Lines {c.get('start_line', '?')}\n```\n{c['text']}\n```")
    return "\n\n".join(parts)


# ── Local baseline (mirrors call_ollama in phase3_teams.py) ──

def call_ollama_baseline(prompt: str, model: str = "deepseek-coder:6.7b", timeout: int = 600):
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": GENERATOR_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 3000},
    }).encode()
    req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
            elapsed = time.time() - start
            return data.get("message", {}).get("content", ""), elapsed, None
    except Exception as e:
        return None, time.time() - start, str(e)


# ── Fugu Ultra call ──

def call_fugu(prompt: str, api_key: str, model: str = "fugu-ultra-20260615",
              effort: str = "high", timeout: int = 600):
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": GENERATOR_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        "reasoning": {"effort": effort},
    }).encode()
    req = urllib.request.Request(
        "https://api.sakana.ai/v1/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    start = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
            elapsed = time.time() - start
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            usage = data.get("usage", {})
            return content, elapsed, usage, None
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:500]
        return None, time.time() - start, {}, f"HTTP {e.code}: {body}"
    except Exception as e:
        return None, time.time() - start, {}, str(e)


def estimate_cost(usage: dict) -> str:
    """fugu-ultra-20260615 standard context: $5/1M input, $30/1M output.
    Orchestration tokens are billed at the SAME rate as output tokens and
    are NOT included in input_tokens/output_tokens -- check token_details."""
    inp = usage.get("input_tokens", usage.get("prompt_tokens", 0))
    out = usage.get("output_tokens", usage.get("completion_tokens", 0))
    details = usage.get("token_details", {}) or usage.get("completion_tokens_details", {})
    orch = details.get("orchestration_tokens", 0) if isinstance(details, dict) else 0

    cost_in = inp / 1_000_000 * 5
    cost_out = out / 1_000_000 * 30
    cost_orch = orch / 1_000_000 * 30  # billed at output rate per docs

    total = cost_in + cost_out + cost_orch
    lines = [
        f"  input_tokens:         {inp}",
        f"  output_tokens:        {out}",
        f"  orchestration_tokens: {orch}  (billed at output rate, hidden from output_tokens above)",
        f"  estimated cost:       ${total:.4f}  (in ${cost_in:.4f} + out ${cost_out:.4f} + orch ${cost_orch:.4f})",
    ]
    if orch == 0:
        lines.append("  NOTE: orchestration_tokens field not found in response -- check raw usage dict below,")
        lines.append("        field name may differ; do not assume zero orchestration cost.")
    return "\n".join(lines)


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)

    chunks_path = sys.argv[1]
    rel_path = sys.argv[2]

    api_key = os.environ.get("SAKANA_API_KEY")
    if not api_key:
        print("SAKANA_API_KEY not set. Run: set SAKANA_API_KEY=your_key_here")
        sys.exit(1)

    question = f"review API key management and rotation, input sanitization, and security issues in {rel_path}"

    print(f"Loading chunks for {rel_path} from {chunks_path}...")
    bundle = load_bundle_for_file(chunks_path, rel_path)
    prompt = build_prompt(bundle, question)
    print(f"Bundle: {len(bundle)} chars, prompt: {len(prompt)} chars\n")

    print("=" * 70)
    print("A) LOCAL BASELINE (deepseek-coder:6.7b)")
    print("=" * 70)
    local_out, local_time, local_err = call_ollama_baseline(prompt)
    if local_err:
        print(f"ERROR: {local_err}")
    else:
        print(f"Time: {local_time:.1f}s\n")
        print(local_out)

    print("\n" + "=" * 70)
    print("B) FUGU ULTRA (fugu-ultra-20260615, effort=high)")
    print("=" * 70)
    fugu_out, fugu_time, fugu_usage, fugu_err = call_fugu(prompt, api_key)
    if fugu_err:
        print(f"ERROR: {fugu_err}")
    else:
        print(f"Time: {fugu_time:.1f}s\n")
        print(fugu_out)
        print("\n--- USAGE / COST ---")
        print(estimate_cost(fugu_usage))
        print("\n--- RAW usage dict (verify field names above against this) ---")
        print(json.dumps(fugu_usage, indent=2))

    print("\n" + "=" * 70)
    print("COMPARE MANUALLY:")
    print("- Did Fugu refuse where local model refused? (check for 'beyond my expertise' etc)")
    print("- Did Fugu cite real file:line from the bundle, or invent plausible-sounding ones?")
    print("- Is the finding density/depth actually better, or just longer?")
    print("- Was the cost above acceptable for this single call? Multiply by your real call volume")
    print("  (2 rounds x N teams x refusal retries) before deciding to wire into config.")
    print("=" * 70)


if __name__ == "__main__":
    main()
