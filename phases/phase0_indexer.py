"""
Phase 0: Deterministic Indexer
Runs once per project (or when files change).
Zero LLM calls. Pure Python + tools.
"""

import os
import sys
import json
import hashlib
import subprocess
import time
from pathlib import Path
from typing import Optional
import fnmatch

import chromadb
from chromadb.config import Settings
import tiktoken
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.panel import Panel
from rich.table import Table

try:
    import tree_sitter_python as tspython
    from tree_sitter import Language, Parser
    TREE_SITTER_AVAILABLE = True
except Exception:
    TREE_SITTER_AVAILABLE = False

console = Console()

# ── File type classification ───────────────────────────────────────────────────

PYTHON_EXTS = {".py", ".pyw"}
TEXT_EXTS   = {".txt", ".md", ".rst", ".log", ".csv", ".ini", ".cfg"}
CONFIG_EXTS = {".yaml", ".yml", ".toml", ".json", ".env", ".env.example",
               ".dockerignore", ".gitignore", ".editorconfig"}
INFRA_EXTS  = {".dockerfile", ".sh", ".bash", ".ps1", ".bat"}
IGNORE_EXTS = {".pyc", ".pyo", ".pyd", ".so", ".dll", ".exe", ".bin",
               ".jpg", ".jpeg", ".png", ".gif", ".svg", ".ico", ".pdf",
               ".zip", ".tar", ".gz", ".rar", ".7z", ".whl", ".egg",
               ".db", ".sqlite", ".sqlite3", ".lock",
               ".pickle", ".pkl", ".npy", ".npz", ".pt", ".pth",
               ".h5", ".hdf5", ".parquet", ".feather"}

IGNORE_DIRS = {
    "node_modules", "__pycache__", ".git", ".svn", ".hg",
    "venv", ".venv", "env", ".env", "virtualenv",
    ".tox", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    "dist", "build", "*.egg-info", ".idea", ".vscode",
    "htmlcov", ".coverage", "site-packages",
    "conversations", "vector_stores", "chromadb",
    "logs",
}

MAX_FILE_SIZE_BYTES = 500_000   # skip files > 500KB
MAX_CHUNK_TOKENS    = 800       # tokens per chunk (larger = fewer chunks = faster)
CHUNK_OVERLAP       = 80        # overlap between chunks

# ── Hashing ───────────────────────────────────────────────────────────────────

def hash_file(path: Path) -> str:
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(65536), b""):
                h.update(block)
    except Exception:
        return "error"
    return h.hexdigest()[:16]

def hash_project(project_path: Path) -> str:
    """Stable hash of entire project for cache keying."""
    h = hashlib.sha256()
    h.update(str(project_path.resolve()).encode())
    return h.hexdigest()[:12]

# ── Gitignore parser ──────────────────────────────────────────────────────────

def load_gitignore_patterns(project_path: Path) -> list[str]:
    patterns = []
    gi = project_path / ".gitignore"
    if gi.exists():
        for line in gi.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                patterns.append(line)
    return patterns

def is_gitignored(path: Path, project_path: Path, patterns: list[str]) -> bool:
    rel = str(path.relative_to(project_path)).replace("\\", "/")
    for p in patterns:
        if fnmatch.fnmatch(rel, p):
            return True
        if fnmatch.fnmatch(path.name, p):
            return True
    return False

# ── File walker ───────────────────────────────────────────────────────────────

def should_skip_dir(dirname: str) -> bool:
    for pattern in IGNORE_DIRS:
        if fnmatch.fnmatch(dirname, pattern) or dirname == pattern:
            return True
    return False

def classify_file(path: Path) -> Optional[str]:
    ext = path.suffix.lower()
    name = path.name.lower()
    if "tfevents" in name:
        return None
    if ext in IGNORE_EXTS:
        return None
    if ext in PYTHON_EXTS:
        return "python"
    if ext in CONFIG_EXTS or name in {".env", ".env.example", "dockerfile", "makefile"}:
        return "config"
    if ext in TEXT_EXTS:
        return "text"
    if ext in INFRA_EXTS or name in {"dockerfile", "makefile", "procfile"}:
        return "infra"
    # unknown but small text-like → try reading as text
    return "other"

def walk_project(project_path: Path, gi_patterns: list[str], output_dir: Path = None) -> list[dict]:
    """Walk project, return list of file metadata dicts.

    output_dir: tool's own output directory (e.g. ./codex_output). Fully
    excluded — the indexer must never index its own prior run artifacts
    (reports, sessions, chromadb, bm25/chunk caches), or content corrupts
    across runs.
    """
    files = []
    output_dir_resolved = output_dir.resolve() if output_dir else None

    for root, dirs, filenames in os.walk(project_path):
        root_path = Path(root)

        # skip tool's own output dir entirely (don't even descend)
        if output_dir_resolved and root_path.resolve() == output_dir_resolved:
            dirs[:] = []
            continue

        # prune ignored / gitignored / output dirs in-place before descending
        dirs[:] = [
            d for d in dirs
            if not should_skip_dir(d)
            and not is_gitignored(root_path / d, project_path, gi_patterns)
            and not (output_dir_resolved and (root_path / d).resolve() == output_dir_resolved)
        ]

        for fname in filenames:
            fpath = root_path / fname
            if is_gitignored(fpath, project_path, gi_patterns):
                continue
            ftype = classify_file(fpath)
            if ftype is None:
                continue
            try:
                size = fpath.stat().st_size
            except Exception:
                continue
            if size > MAX_FILE_SIZE_BYTES:
                continue
            rel = str(fpath.relative_to(project_path)).replace("\\", "/")
            files.append({
                "path": str(fpath),
                "rel_path": rel,
                "type": ftype,
                "size": size,
                "hash": hash_file(fpath),
            })
    return files

# ── Token counting ────────────────────────────────────────────────────────────

try:
    _enc = tiktoken.get_encoding("cl100k_base")
except Exception:
    _enc = None

def count_tokens(text: str) -> int:
    if _enc:
        return len(_enc.encode(text))
    return len(text) // 4  # rough fallback

# ── AST parsing (Python) ──────────────────────────────────────────────────────

def parse_python_ast(source: str, rel_path: str) -> dict:
    """Extract functions, classes, imports from Python source using tree-sitter."""
    result = {
        "functions": [],
        "classes": [],
        "imports": [],
        "calls": [],
    }
    if not TREE_SITTER_AVAILABLE:
        return result
    try:
        PY_LANGUAGE = Language(tspython.language())
        parser = Parser(PY_LANGUAGE)
        tree = parser.parse(source.encode())
        root = tree.root_node

        def walk(node):
            if node.type == "function_definition":
                name_node = node.child_by_field_name("name")
                if name_node:
                    result["functions"].append({
                        "name": name_node.text.decode(),
                        "line": node.start_point[0] + 1,
                        "file": rel_path,
                    })
            elif node.type == "class_definition":
                name_node = node.child_by_field_name("name")
                if name_node:
                    result["classes"].append({
                        "name": name_node.text.decode(),
                        "line": node.start_point[0] + 1,
                        "file": rel_path,
                    })
            elif node.type in ("import_statement", "import_from_statement"):
                result["imports"].append({
                    "text": node.text.decode(),
                    "line": node.start_point[0] + 1,
                    "file": rel_path,
                })
            elif node.type == "call":
                fn = node.child_by_field_name("function")
                if fn:
                    result["calls"].append({
                        "name": fn.text.decode(),
                        "line": node.start_point[0] + 1,
                        "file": rel_path,
                    })
            for child in node.children:
                walk(child)

        walk(root)
    except Exception as e:
        result["parse_error"] = str(e)
    return result

# ── Chunking ──────────────────────────────────────────────────────────────────

def chunk_python_file(source: str, rel_path: str, ast_info: dict) -> list[dict]:
    """Chunk Python file at function/class boundaries when possible."""
    chunks = []
    lines = source.splitlines()

    # collect boundary line numbers from AST
    boundaries = sorted(set(
        [f["line"] - 1 for f in ast_info.get("functions", [])] +
        [c["line"] - 1 for c in ast_info.get("classes", [])] +
        [0]
    ))
    boundaries.append(len(lines))

    for i in range(len(boundaries) - 1):
        start = boundaries[i]
        end   = boundaries[i + 1]
        chunk_lines = lines[start:end]
        text = "\n".join(chunk_lines).strip()
        if not text:
            continue
        # if chunk too big, split by tokens
        if count_tokens(text) > MAX_CHUNK_TOKENS:
            sub_chunks = split_by_tokens(text, MAX_CHUNK_TOKENS, CHUNK_OVERLAP)
            for j, sc in enumerate(sub_chunks):
                chunks.append({
                    "text": sc,
                    "rel_path": rel_path,
                    "start_line": start + 1,
                    "chunk_index": f"{i}_{j}",
                    "type": "python",
                })
        else:
            chunks.append({
                "text": text,
                "rel_path": rel_path,
                "start_line": start + 1,
                "chunk_index": str(i),
                "type": "python",
            })
    return chunks

def chunk_text_file(source: str, rel_path: str, ftype: str) -> list[dict]:
    """Chunk non-Python files by token windows with overlap."""
    chunks_text = split_by_tokens(source, MAX_CHUNK_TOKENS, CHUNK_OVERLAP)
    return [
        {
            "text": t,
            "rel_path": rel_path,
            "start_line": i * (MAX_CHUNK_TOKENS - CHUNK_OVERLAP) + 1,
            "chunk_index": str(i),
            "type": ftype,
        }
        for i, t in enumerate(chunks_text)
        if t.strip()
    ]

def split_by_tokens(text: str, max_tokens: int, overlap: int) -> list[str]:
    words = text.split()
    chunks, current, count = [], [], 0
    for word in words:
        wt = count_tokens(word + " ")
        if count + wt > max_tokens and current:
            chunks.append(" ".join(current))
            # keep overlap
            overlap_words = current[-overlap:] if overlap < len(current) else current
            current = overlap_words.copy()
            count = sum(count_tokens(w + " ") for w in current)
        current.append(word)
        count += wt
    if current:
        chunks.append(" ".join(current))
    return chunks

# ── Linter runner ─────────────────────────────────────────────────────────────

def run_linters(project_path: Path, output_dir: Path) -> dict:
    results = {"ruff": [], "bandit": [], "ran": False}
    linter_cache = output_dir / "linter_baseline.json"

    ruff_findings = []
    try:
        r = subprocess.run(
            ["ruff", "check", str(project_path), "--output-format", "json",
             "--quiet", "--no-cache"],
            capture_output=True, text=True, timeout=60
        )
        if r.stdout.strip():
            raw = json.loads(r.stdout)
            for item in raw:
                ruff_findings.append({
                    "file": item.get("filename", ""),
                    "line": item.get("location", {}).get("row", 0),
                    "code": item.get("code", ""),
                    "message": item.get("message", ""),
                    "tool": "ruff",
                })
        results["ruff"] = ruff_findings
    except FileNotFoundError:
        results["ruff_error"] = "ruff not found in PATH"
    except Exception as e:
        results["ruff_error"] = str(e)

    bandit_findings = []
    try:
        r = subprocess.run(
            ["bandit", "-r", str(project_path), "-f", "json", "-q"],
            capture_output=True, text=True, timeout=60
        )
        output = r.stdout.strip()
        if output:
            raw = json.loads(output)
            for item in raw.get("results", []):
                bandit_findings.append({
                    "file": item.get("filename", ""),
                    "line": item.get("line_number", 0),
                    "severity": item.get("issue_severity", ""),
                    "confidence": item.get("issue_confidence", ""),
                    "message": item.get("issue_text", ""),
                    "test_id": item.get("test_id", ""),
                    "tool": "bandit",
                })
        results["bandit"] = bandit_findings
    except FileNotFoundError:
        results["bandit_error"] = "bandit not found in PATH"
    except Exception as e:
        results["bandit_error"] = str(e)

    results["ran"] = True
    linter_cache.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results

# ── Embeddings via Ollama ─────────────────────────────────────────────────────

def get_embeddings_batch_ollama(texts: list[str], model: str = "nomic-embed-text") -> list:
    """Get embeddings for a batch of texts in ONE API call."""
    import urllib.request
    truncated = [t[:3000] for t in texts]
    payload = json.dumps({"model": model, "input": truncated}).encode()
    req = urllib.request.Request(
        "http://localhost:11434/api/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
            embeddings = data.get("embeddings", [])
            while len(embeddings) < len(texts):
                embeddings.append(None)
            return embeddings
    except Exception as e:
        console.print(f"[yellow]Embedding batch error: {e}[/yellow]")
        return [None] * len(texts)

def get_embedding_ollama(text: str, model: str = "nomic-embed-text") -> Optional[list[float]]:
    """Single embedding."""
    results = get_embeddings_batch_ollama([text], model)
    return results[0] if results else None

# ── ChromaDB ──────────────────────────────────────────────────────────────────

def get_chroma_collection(index_dir: Path, project_hash: str):
    client = chromadb.PersistentClient(
        path=str(index_dir / "chromadb"),
        settings=Settings(anonymized_telemetry=False)
    )
    collection = client.get_or_create_collection(
        name=f"codex_{project_hash}",
        metadata={"hnsw:space": "cosine"}
    )
    return client, collection

# ── BM25 index ────────────────────────────────────────────────────────────────

def build_bm25_index(chunks: list[dict], output_dir: Path):
    """Save chunks for BM25 search (loaded at query time)."""
    bm25_file = output_dir / "bm25_corpus.json"
    corpus = [{"id": f"{c['rel_path']}::{c['chunk_index']}", "text": c["text"], "rel_path": c["rel_path"]} for c in chunks]
    bm25_file.write_text(json.dumps(corpus, indent=2), encoding="utf-8")
    return len(corpus)

# ── Project manifest (compressed) ────────────────────────────────────────────

def build_manifest(
    project_path: Path,
    files: list[dict],
    ast_symbols: dict,
    linter_results: dict,
) -> dict:
    """Build compressed manifest < 4000 tokens for Planner."""
    # top-level dirs
    top_dirs = sorted(set(
        f["rel_path"].split("/")[0]
        for f in files
        if "/" in f["rel_path"]
    ))

    # file counts per type
    type_counts = {}
    for f in files:
        type_counts[f["type"]] = type_counts.get(f["type"], 0) + 1

    # entry points heuristic
    entry_points = [
        f["rel_path"] for f in files
        if f["type"] == "python" and Path(f["rel_path"]).name in {
            "main.py", "app.py", "server.py", "run.py",
            "manage.py", "wsgi.py", "asgi.py", "__main__.py"
        }
    ]

    # config files
    config_files = [f["rel_path"] for f in files if f["type"] == "config"][:20]

    # top symbols
    all_functions = ast_symbols.get("functions", [])[:30]
    all_classes   = ast_symbols.get("classes", [])[:20]

    # linter summary
    linter_summary = {
        "ruff_issues": len(linter_results.get("ruff", [])),
        "bandit_issues": len(linter_results.get("bandit", [])),
        "high_severity": len([
            i for i in linter_results.get("bandit", [])
            if i.get("severity") == "HIGH"
        ])
    }

    manifest = {
        "project_path": str(project_path),
        "total_files": len(files),
        "top_level_dirs": top_dirs[:20],
        "file_counts_by_type": type_counts,
        "entry_points": entry_points,
        "config_files": config_files,
        "key_functions": [f"{fn['file']}:{fn['line']} {fn['name']}" for fn in all_functions],
        "key_classes":   [f"{cl['file']}:{cl['line']} {cl['name']}" for cl in all_classes],
        "linter_summary": linter_summary,
        "total_size_kb": sum(f["size"] for f in files) // 1024,
    }

    # check token count — warn if too large
    manifest_str = json.dumps(manifest)
    tokens = count_tokens(manifest_str)
    manifest["_manifest_tokens"] = tokens
    if tokens > 4000:
        console.print(f"[yellow]Warning: manifest is {tokens} tokens (target < 4000). "
                      f"Planner may struggle with local model.[/yellow]")
    return manifest

# ── Repository Knowledge Base ─────────────────────────────────────────────────

def build_repo_knowledge_base(
    project_path: Path,
    files: list[dict],
    ast_symbols: dict,
    manifest: dict,
    output_dir: Path,
) -> dict:
    """Persistent structural knowledge about this repo."""
    kb_file = output_dir / "repo_knowledge_base.json"

    # try to detect frameworks from imports
    all_imports = [i["text"] for i in ast_symbols.get("imports", [])]
    frameworks = []
    framework_map = {
        "fastapi": "FastAPI", "flask": "Flask", "django": "Django",
        "aiohttp": "aiohttp", "tornado": "Tornado", "starlette": "Starlette",
        "sqlalchemy": "SQLAlchemy", "alembic": "Alembic",
        "pydantic": "Pydantic", "celery": "Celery",
        "pytest": "pytest", "unittest": "unittest",
        "click": "Click", "typer": "Typer",
        "redis": "Redis", "pymongo": "MongoDB",
        "pandas": "Pandas", "numpy": "NumPy",
        "torch": "PyTorch", "tensorflow": "TensorFlow",
    }
    for imp in all_imports:
        for key, name in framework_map.items():
            if key in imp.lower() and name not in frameworks:
                frameworks.append(name)

    # auth-related files heuristic
    auth_files = [f["rel_path"] for f in files if any(
        kw in f["rel_path"].lower() for kw in ["auth", "login", "jwt", "token", "session", "oauth"]
    )]

    # db-related files
    db_files = [f["rel_path"] for f in files if any(
        kw in f["rel_path"].lower() for kw in ["model", "schema", "database", "db", "migration", "alembic"]
    )]

    # route files
    route_files = [f["rel_path"] for f in files if any(
        kw in f["rel_path"].lower() for kw in ["route", "router", "view", "endpoint", "api"]
    )]

    kb = {
        "project_path": str(project_path),
        "last_updated": time.strftime("%Y-%m-%d"),
        "frameworks": frameworks,
        "architecture_summary": f"Project with {manifest['total_files']} files, "
                                f"{manifest['file_counts_by_type'].get('python', 0)} Python files.",
        "important_modules": list(set(auth_files + db_files + route_files))[:20],
        "entry_points": manifest["entry_points"],
        "database_layer": db_files[:10],
        "auth_flow": auth_files[:10],
        "api_routes": route_files[:10],
        "known_issues_count": manifest["linter_summary"]["ruff_issues"] + manifest["linter_summary"]["bandit_issues"],
        "session_history": [],
    }

    kb_file.write_text(json.dumps(kb, indent=2), encoding="utf-8")
    return kb

# ── Main indexer ──────────────────────────────────────────────────────────────

def run_indexer(project_path: str, config: dict, force_reindex: bool = False) -> dict:
    """
    Main entry point for Phase 0.
    Returns index metadata dict.
    """
    project_path = Path(project_path).resolve()
    if not project_path.exists():
        console.print(f"[red]Project path not found: {project_path}[/red]")
        sys.exit(1)

    output_dir_base = Path(config.get("output", {}).get("output_dir", "./codex_output")).resolve()
    proj_hash = hash_project(project_path)
    index_dir = output_dir_base / "index" / proj_hash
    index_dir.mkdir(parents=True, exist_ok=True)

    meta_file   = index_dir / "index_meta.json"
    chunks_file = index_dir / "chunks.json"

    embed_model = config.get("retrieval", {}).get("embedding_model", "nomic-embed-text")

    console.print(Panel(
        f"[bold cyan]CODEX COUNCIL — Phase 0: Indexer[/bold cyan]\n"
        f"Project: [green]{project_path}[/green]\n"
        f"Index:   [dim]{index_dir}[/dim]",
        expand=False
    ))

    # ── load previous meta if exists ──────────────────────────────────────────
    prev_meta = {}
    prev_hashes = {}
    if meta_file.exists() and not force_reindex:
        try:
            prev_meta = json.loads(meta_file.read_text(encoding="utf-8"))
            prev_hashes = {f["rel_path"]: f["hash"] for f in prev_meta.get("files", [])}
            console.print(f"[dim]Found existing index ({len(prev_hashes)} files). Checking for changes...[/dim]")
        except Exception:
            prev_hashes = {}

    # ── walk project ──────────────────────────────────────────────────────────
    # output_dir_base resolved to absolute above, so exclusion holds regardless
    # of cwd the tool is invoked from.
    gi_patterns = load_gitignore_patterns(project_path)
    with console.status("[bold green]Scanning project files..."):
        files = walk_project(project_path, gi_patterns, output_dir_base)

    console.print(f"  Found [cyan]{len(files)}[/cyan] indexable files")

    # ── determine what needs re-indexing ─────────────────────────────────────
    changed_files = []
    new_files     = []
    for f in files:
        prev_hash = prev_hashes.get(f["rel_path"])
        if prev_hash is None:
            new_files.append(f)
        elif prev_hash != f["hash"]:
            changed_files.append(f)

    files_to_index = new_files + changed_files
    unchanged_count = len(files) - len(files_to_index)

    if not files_to_index and prev_meta:
        console.print(f"  [green]No changes detected.[/green] Using cached index.")
        return prev_meta

    console.print(f"  [yellow]{len(new_files)} new[/yellow], "
                  f"[yellow]{len(changed_files)} changed[/yellow], "
                  f"[dim]{unchanged_count} unchanged[/dim]")

    # ── AST parsing ───────────────────────────────────────────────────────────
    all_ast = {"functions": [], "classes": [], "imports": [], "calls": []}
    chunks_to_add = []

    if not TREE_SITTER_AVAILABLE:
        console.print("[yellow]tree-sitter not available — skipping AST parsing[/yellow]")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        console=console,
    ) as progress:
        task = progress.add_task("Parsing + chunking files...", total=len(files_to_index))

        for f in files_to_index:
            fpath = Path(f["path"])
            try:
                source = fpath.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                progress.advance(task)
                continue

            if f["type"] == "python" and TREE_SITTER_AVAILABLE:
                ast_info = parse_python_ast(source, f["rel_path"])
                for key in all_ast:
                    all_ast[key].extend(ast_info.get(key, []))
                file_chunks = chunk_python_file(source, f["rel_path"], ast_info)
            else:
                file_chunks = chunk_text_file(source, f["rel_path"], f["type"])

            chunks_to_add.extend(file_chunks)
            progress.advance(task)

    console.print(f"  Generated [cyan]{len(chunks_to_add)}[/cyan] chunks")

    # ── load existing chunks (for unchanged files) ────────────────────────────
    existing_chunks = []
    if chunks_file.exists() and prev_meta:
        try:
            all_existing = json.loads(chunks_file.read_text(encoding="utf-8"))
            changed_paths = {f["rel_path"] for f in files_to_index}
            current_paths = {f["rel_path"] for f in files}
            existing_chunks = [
                c for c in all_existing
                if c["rel_path"] not in changed_paths and c["rel_path"] in current_paths
            ]
        except Exception:
            existing_chunks = []

    all_chunks = existing_chunks + chunks_to_add
    chunks_file.write_text(json.dumps(all_chunks, indent=2), encoding="utf-8")

    # ── BM25 index ────────────────────────────────────────────────────────────
    with console.status("Building BM25 keyword index..."):
        bm25_count = build_bm25_index(all_chunks, index_dir)
    console.print(f"  BM25 index: [cyan]{bm25_count}[/cyan] documents")

    # ── ChromaDB embeddings ───────────────────────────────────────────────────
    console.print(f"\n[bold]Building embeddings[/bold] (model: {embed_model})")
    console.print("[dim]This may take a few minutes on first run...[/dim]")

    _, collection = get_chroma_collection(index_dir, proj_hash)

    # remove old chunks for changed files from ChromaDB
    if changed_files:
        changed_paths = {f["rel_path"] for f in changed_files}
        try:
            existing_ids = collection.get()["ids"]
            ids_to_delete = [
                id_ for id_ in existing_ids
                if any(cp in id_ for cp in changed_paths)
            ]
            if ids_to_delete:
                collection.delete(ids=ids_to_delete)
        except Exception:
            pass

    # purge ids for files no longer in current scope at all (e.g. excluded
    # by a new IGNORE_DIRS entry, or deleted from disk). The block above
    # only handles CHANGED files -- a file dropped from scope entirely was
    # never "changed", it just vanished from walk_project's output, so its
    # embeddings would otherwise persist in ChromaDB forever and keep
    # surfacing in vector search results indefinitely.
    try:
        current_paths = {f["rel_path"] for f in files}
        existing_ids = collection.get()["ids"]
        orphan_ids = [
            id_ for id_ in existing_ids
            if id_.rsplit("::", 1)[0] not in current_paths
        ]
        if orphan_ids:
            console.print(f"  [yellow]Purging {len(orphan_ids)} orphaned embedding(s) for files no longer in scope[/yellow]")
            collection.delete(ids=orphan_ids)
    except Exception:
        pass

    # add new chunks to ChromaDB
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        console=console,
    ) as progress:
        # batch_size 300: send 300 texts to Ollama in ONE API call
        batch_size = 300
        task = progress.add_task("Embedding chunks...", total=len(chunks_to_add))
        for i in range(0, len(chunks_to_add), batch_size):
            batch = chunks_to_add[i:i+batch_size]
            texts = [c["text"] for c in batch]

            # ONE API call for entire batch
            batch_embeds = get_embeddings_batch_ollama(texts, embed_model)

            ids, docs, metas, embeds = [], [], [], []
            for c, emb in zip(batch, batch_embeds):
                if emb is None:
                    continue
                chunk_id = f"{c['rel_path']}::{c['chunk_index']}"
                ids.append(chunk_id)
                docs.append(c["text"])
                metas.append({
                    "rel_path": c["rel_path"],
                    "start_line": c.get("start_line", 0),
                    "type": c.get("type", "unknown"),
                })
                embeds.append(emb)

            if ids:
                try:
                    collection.add(
                        ids=ids,
                        documents=docs,
                        metadatas=metas,
                        embeddings=embeds,
                    )
                except Exception as e:
                    console.print(f"[yellow]ChromaDB add error: {e}[/yellow]")

            progress.advance(task, len(batch))

    # ── Linters ───────────────────────────────────────────────────────────────
    run_linters_flag = config.get("tools", {}).get("linter_on_index", True)
    linter_results = {"ruff": [], "bandit": [], "ran": False}
    if run_linters_flag:
        with console.status("Running linters (ruff + bandit)..."):
            linter_results = run_linters(project_path, index_dir)
        console.print(
            f"  Linters: [cyan]{len(linter_results.get('ruff', []))}[/cyan] ruff issues, "
            f"[cyan]{len(linter_results.get('bandit', []))}[/cyan] bandit issues"
        )

    # ── Manifest ──────────────────────────────────────────────────────────────
    with console.status("Building project manifest..."):
        manifest = build_manifest(project_path, files, all_ast, linter_results)

    console.print(f"  Manifest: [cyan]{manifest['_manifest_tokens']}[/cyan] tokens")

    # ── Repo Knowledge Base ───────────────────────────────────────────────────
    with console.status("Building Repository Knowledge Base..."):
        kb = build_repo_knowledge_base(project_path, files, all_ast, manifest, index_dir)

    console.print(f"  Frameworks detected: [cyan]{', '.join(kb['frameworks']) or 'none detected'}[/cyan]")

    # ── Save meta ─────────────────────────────────────────────────────────────
    meta = {
        "project_path": str(project_path),
        "project_hash": proj_hash,
        "index_dir": str(index_dir),
        "total_files": len(files),
        "total_chunks": len(all_chunks),
        "files": files,
        "ast_summary": {
            "functions": len(all_ast["functions"]),
            "classes":   len(all_ast["classes"]),
            "imports":   len(all_ast["imports"]),
        },
        "manifest": manifest,
        "repo_kb": kb,
        "linter_summary": {
            "ruff":   len(linter_results.get("ruff", [])),
            "bandit": len(linter_results.get("bandit", [])),
        },
        "embed_model": embed_model,
        "indexed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # ── Summary table ─────────────────────────────────────────────────────────
    table = Table(title="Index Summary", show_header=True)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Files indexed",    str(len(files)))
    table.add_row("Chunks created",   str(len(all_chunks)))
    table.add_row("Functions found",  str(len(all_ast["functions"])))
    table.add_row("Classes found",    str(len(all_ast["classes"])))
    table.add_row("Ruff issues",      str(len(linter_results.get("ruff", []))))
    table.add_row("Bandit issues",    str(len(linter_results.get("bandit", []))))
    table.add_row("Manifest tokens",  str(manifest["_manifest_tokens"]))
    table.add_row("Frameworks",       ", ".join(kb["frameworks"]) or "none")
    console.print(table)
    console.print(f"\n[bold green]✓ Phase 0 complete.[/bold green] Index saved to [dim]{index_dir}[/dim]\n")

    return meta


if __name__ == "__main__":
    # quick standalone test
    import sys
    if len(sys.argv) < 2:
        print("Usage: python phase0_indexer.py <project_path>")
        sys.exit(1)

    dummy_config = {
        "retrieval": {"embedding_model": "nomic-embed-text"},
        "output":    {"output_dir": "./codex_output"},
        "tools":     {"linter_on_index": True},
    }
    run_indexer(sys.argv[1], dummy_config)