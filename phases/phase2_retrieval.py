"""
Phase 2: Hybrid Retrieval
Combines semantic search (ChromaDB) + BM25 keyword search + AST symbol lookup.
Pure Python — zero LLM calls, zero API cost.
Produces token-budgeted context bundle per activated team.
"""

import json
import math
import time
from pathlib import Path
from typing import Optional
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()

# ── BM25 implementation ───────────────────────────────────────────────────────

class BM25:
    """Lightweight BM25 scorer — no external dependency."""
    def __init__(self, corpus: list[dict], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b  = b
        self.corpus = corpus
        self.n = len(corpus)
        self.avgdl = 0.0
        self.df: dict[str, int] = {}
        self.idf: dict[str, float] = {}
        self._tokenized: list[list[str]] = []
        self._build()

    def _tokenize(self, text: str) -> list[str]:
        return text.lower().split()

    def _build(self):
        lengths = []
        for doc in self.corpus:
            tokens = self._tokenize(doc["text"])
            self._tokenized.append(tokens)
            lengths.append(len(tokens))
            seen = set(tokens)
            for t in seen:
                self.df[t] = self.df.get(t, 0) + 1
        self.avgdl = sum(lengths) / max(len(lengths), 1)
        for term, df in self.df.items():
            self.idf[term] = math.log((self.n - df + 0.5) / (df + 0.5) + 1)

    def score(self, query: str, doc_idx: int) -> float:
        tokens = self._tokenize(query)
        doc_tokens = self._tokenized[doc_idx]
        dl = len(doc_tokens)
        score = 0.0
        tf_map: dict[str, int] = {}
        for t in doc_tokens:
            tf_map[t] = tf_map.get(t, 0) + 1
        for term in tokens:
            if term not in self.idf:
                continue
            tf = tf_map.get(term, 0)
            num = tf * (self.k1 + 1)
            den = tf + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1))
            score += self.idf[term] * num / den
        return score

    def search(self, query: str, top_k: int = 15) -> list[tuple[int, float]]:
        scores = [(i, self.score(query, i)) for i in range(self.n)]
        scores.sort(key=lambda x: x[1], reverse=True)
        return [(i, s) for i, s in scores[:top_k] if s > 0]


# ── Load BM25 corpus ──────────────────────────────────────────────────────────

def load_bm25(index_dir: Path) -> Optional[tuple[BM25, list[dict]]]:
    bm25_file = index_dir / "bm25_corpus.json"
    if not bm25_file.exists():
        console.print("[yellow]BM25 corpus not found — skipping keyword search[/yellow]")
        return None
    try:
        corpus = json.loads(bm25_file.read_text(encoding="utf-8"))
        bm25 = BM25(corpus)
        return bm25, corpus
    except Exception as e:
        console.print(f"[yellow]BM25 load error: {e}[/yellow]")
        return None


# ── ChromaDB semantic search ──────────────────────────────────────────────────

def semantic_search(
    query: str,
    index_dir: Path,
    project_hash: str,
    embed_model: str,
    top_k: int = 15,
) -> list[dict]:
    """Search ChromaDB using query embedding."""
    try:
        import chromadb
        from chromadb.config import Settings
    except ImportError:
        console.print("[yellow]chromadb not installed — skipping semantic search[/yellow]")
        return []

    # get query embedding from Ollama
    import urllib.request
    payload = json.dumps({"model": embed_model, "input": [query[:3000]]}).encode()
    req = urllib.request.Request(
        "http://localhost:11434/api/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
            embeddings = data.get("embeddings", [])
            if not embeddings:
                return []
            query_emb = embeddings[0]
    except Exception as e:
        console.print(f"[yellow]Query embedding error: {e}[/yellow]")
        return []

    # query ChromaDB
    try:
        client = chromadb.PersistentClient(
            path=str(index_dir / "chromadb"),
            settings=Settings(anonymized_telemetry=False)
        )
        collection = client.get_collection(f"codex_{project_hash}")
        results = collection.query(
            query_embeddings=[query_emb],
            n_results=min(top_k, collection.count()),
            include=["documents", "metadatas", "distances"],
        )
    except Exception as e:
        console.print(f"[yellow]ChromaDB query error: {e}[/yellow]")
        return []

    hits = []
    if results and results.get("ids"):
        ids       = results["ids"][0]
        docs      = results["documents"][0]
        metas     = results["metadatas"][0]
        distances = results["distances"][0]
        for id_, doc, meta, dist in zip(ids, docs, metas, distances):
            # cosine distance → similarity
            similarity = 1.0 - dist
            hits.append({
                "chunk_id":   id_,
                "text":       doc,
                "rel_path":   meta.get("rel_path", ""),
                "start_line": meta.get("start_line", 0),
                "type":       meta.get("type", "unknown"),
                "score":      round(similarity, 4),
                "source":     "semantic",
            })
    return hits


# ── AST symbol search ─────────────────────────────────────────────────────────

def symbol_search(query: str, index_meta: dict, top_k: int = 10) -> list[dict]:
    """Find files/chunks containing function/class names mentioned in query."""
    manifest = index_meta.get("manifest", {})
    files    = index_meta.get("files", [])

    # extract symbol names from manifest
    key_functions = manifest.get("key_functions", [])
    key_classes   = manifest.get("key_classes", [])

    query_lower = query.lower()
    hits = []

    for fn_str in key_functions:
        # format: "path:line name"
        parts = fn_str.split(" ", 1)
        if len(parts) == 2:
            location, name = parts
            if name.lower() in query_lower or any(
                word in name.lower() for word in query_lower.split()
                if len(word) > 3
            ):
                rel_path = location.split(":")[0] if ":" in location else location
                line     = int(location.split(":")[1]) if ":" in location else 0
                # find the actual file content
                file_info = next((f for f in files if f["rel_path"] == rel_path), None)
                if file_info:
                    hits.append({
                        "chunk_id":   f"{rel_path}::sym_{name}",
                        "text":       f"# Function: {name}\n# File: {rel_path}:{line}",
                        "rel_path":   rel_path,
                        "start_line": line,
                        "type":       "symbol",
                        "score":      0.75,
                        "source":     "symbol",
                        "symbol_name": name,
                    })

    for cl_str in key_classes:
        parts = cl_str.split(" ", 1)
        if len(parts) == 2:
            location, name = parts
            if name.lower() in query_lower or any(
                word in name.lower() for word in query_lower.split()
                if len(word) > 3
            ):
                rel_path = location.split(":")[0] if ":" in location else location
                line     = int(location.split(":")[1]) if ":" in location else 0
                hits.append({
                    "chunk_id":   f"{rel_path}::sym_class_{name}",
                    "text":       f"# Class: {name}\n# File: {rel_path}:{line}",
                    "rel_path":   rel_path,
                    "start_line": line,
                    "type":       "symbol",
                    "score":      0.75,
                    "source":     "symbol",
                    "symbol_name": name,
                })

    return hits[:top_k]


# ── Config/test adjacency ─────────────────────────────────────────────────────

def adjacency_search(retrieved_paths: set[str], index_meta: dict) -> list[dict]:
    """Pull config + test files related to already-retrieved source files."""
    files = index_meta.get("files", [])
    hits  = []

    # get base names of retrieved files
    base_names = {Path(p).stem.lower() for p in retrieved_paths}

    for f in files:
        rel = f["rel_path"]
        stem = Path(rel).stem.lower()
        ftype = f.get("type", "")

        # skip already retrieved
        if rel in retrieved_paths:
            continue

        # config files related to retrieved source
        if ftype == "config" and any(bn in stem or stem in bn for bn in base_names):
            hits.append({
                "chunk_id":   f"{rel}::adjacency",
                "text":       f"# Related config: {rel}",
                "rel_path":   rel,
                "start_line": 0,
                "type":       "config_adjacency",
                "score":      0.6,
                "source":     "adjacency",
            })

        # test files related to retrieved source
        if ftype == "python" and (
            rel.startswith("test") or "/test" in rel or
            stem.startswith("test_") or stem.endswith("_test")
        ):
            if any(bn in stem or stem.replace("test_", "") in base_names for bn in base_names):
                hits.append({
                    "chunk_id":   f"{rel}::adjacency_test",
                    "text":       f"# Related test: {rel}",
                    "rel_path":   rel,
                    "start_line": 0,
                    "type":       "test_adjacency",
                    "score":      0.55,
                    "source":     "adjacency",
                })

    return hits[:5]


# ── Merge + deduplicate ───────────────────────────────────────────────────────

def merge_results(all_hits: list[dict], top_k: int) -> list[dict]:
    """Merge hits from multiple strategies, deduplicate by chunk_id, sort by score."""
    seen    = {}
    for hit in all_hits:
        cid = hit["chunk_id"]
        if cid not in seen or hit["score"] > seen[cid]["score"]:
            seen[cid] = hit
    merged = list(seen.values())
    merged.sort(key=lambda x: x["score"], reverse=True)
    return merged[:top_k]


# ── Token budget enforcement ──────────────────────────────────────────────────

def count_tokens_approx(text: str) -> int:
    """Approximate token count without tiktoken dependency."""
    return len(text) // 4

def apply_token_budget(
    chunks: list[dict],
    generator_model: str,
    config: dict,
    budget_ratio: float = 0.60,
) -> list[dict]:
    """Trim chunk list to fit within generator's context budget."""
    from core.config_loader import get_context_window
    ctx_window = get_context_window(generator_model, config)
    max_tokens = int(ctx_window * budget_ratio)

    # reserve tokens for system prompt + question + response
    reserve    = 2000
    available  = max_tokens - reserve

    result     = []
    used       = 0
    for chunk in chunks:
        tokens = count_tokens_approx(chunk["text"])
        if used + tokens > available:
            break
        result.append(chunk)
        used += tokens

    return result, used


# ── Load full file content for a chunk ───────────────────────────────────────

def fetch_file_chunks(rel_path: str, index_meta: dict) -> list[dict]:
    """
    Direct path-based fetch — used by Mediator for missing evidence.
    Reads file directly, returns as chunks.
    """
    files = index_meta.get("files", [])
    file_info = next((f for f in files if f["rel_path"] == rel_path), None)
    if not file_info:
        return []
    try:
        content = Path(file_info["path"]).read_text(encoding="utf-8", errors="ignore")
        return [{
            "chunk_id":   f"{rel_path}::full",
            "text":       content[:8000],  # cap at 8000 chars
            "rel_path":   rel_path,
            "start_line": 1,
            "type":       file_info.get("type", "unknown"),
            "score":      1.0,
            "source":     "direct_fetch",
        }]
    except Exception as e:
        console.print(f"[yellow]fetch_file_chunks error ({rel_path}): {e}[/yellow]")
        return []


# ── Confidence assessment ─────────────────────────────────────────────────────

def assess_retrieval_confidence(
    hits: list[dict],
    query: str,
    threshold: float = 0.45,
) -> dict:
    """Assess confidence of retrieval results for a single query."""
    if not hits:
        return {"confidence": 0.0, "level": "none", "warning": "No results found"}

    top_score = hits[0]["score"] if hits else 0.0
    avg_score = sum(h["score"] for h in hits[:5]) / min(len(hits), 5)

    if top_score >= 0.7:
        level = "high"
    elif top_score >= threshold:
        level = "medium"
    else:
        level = "low"

    result = {
        "confidence": round(avg_score, 3),
        "top_score":  round(top_score, 3),
        "level":      level,
        "n_results":  len(hits),
    }
    if level == "low":
        result["warning"] = (
            f"Low retrieval confidence ({top_score:.0%}) for query: '{query}'. "
            f"Results may not be relevant."
        )
    return result


# ── Build context bundle ──────────────────────────────────────────────────────

def build_context_bundle(
    chunks: list[dict],
    index_meta: dict,
    linter_findings: list[dict] = None,
    team_name: str = "",
) -> str:
    """
    Build focused_context_{team}.md string from retrieved chunks.
    Includes actual file content for symbol/adjacency hits.
    """
    files = index_meta.get("files", [])
    lines = [f"# Context Bundle for {team_name.upper()} Team\n"]

    # group by file
    by_file: dict[str, list[dict]] = {}
    for chunk in chunks:
        rel = chunk["rel_path"]
        by_file.setdefault(rel, []).append(chunk)

    for rel_path, file_chunks in by_file.items():
        lines.append(f"\n## File: {rel_path}")

        # for symbol/adjacency hits, load actual file content
        sources = {c["source"] for c in file_chunks}
        if sources <= {"symbol", "adjacency", "config_adjacency", "test_adjacency"}:
            file_info = next((f for f in files if f["rel_path"] == rel_path), None)
            if file_info:
                try:
                    content = Path(file_info["path"]).read_text(encoding="utf-8", errors="ignore")
                    lines.append(f"```\n{content[:4000]}\n```")
                    continue
                except Exception:
                    pass

        # for regular chunks, use chunk text
        for chunk in sorted(file_chunks, key=lambda c: c.get("start_line", 0)):
            start = chunk.get("start_line", 0)
            score = chunk.get("score", 0)
            lines.append(f"\n### Lines ~{start} (relevance: {score:.0%})")
            lines.append(f"```\n{chunk['text']}\n```")

    # append relevant linter findings
    if linter_findings:
        relevant = [
            f for f in linter_findings
            if any(rel in f.get("file", "") for rel in by_file.keys())
        ]
        if relevant:
            lines.append("\n## Linter Findings (pre-computed)")
            for f in relevant[:20]:
                tool = f.get("tool", "")
                msg  = f.get("message", "")
                file = f.get("file", "")
                line = f.get("line", 0)
                sev  = f.get("severity", "")
                lines.append(f"- [{tool}] {file}:{line} {sev} — {msg}")

    return "\n".join(lines)


# ── Main retrieval ────────────────────────────────────────────────────────────

def run_retrieval(
    plan: dict,
    index_meta: dict,
    config: dict,
) -> dict:
    """
    Main Phase 2 entry point.
    Returns dict: team_name → {bundle, chunks, coverage, confidence}
    """
    queries      = plan.get("retrieval_queries", [])
    teams        = plan.get("specialist_teams", {})
    active_teams = [t for t, v in teams.items() if v.get("activate")]

    embed_model  = config.get("retrieval", {}).get("embedding_model", "nomic-embed-text")
    top_k        = config.get("retrieval", {}).get("top_k", 15)
    threshold    = config.get("retrieval", {}).get("confidence_threshold", 0.45)
    budget_ratio = config.get("retrieval", {}).get("context_budget_ratio", 0.60)

    index_dir    = Path(index_meta.get("index_dir", "codex_output/index"))
    proj_hash    = index_meta.get("project_hash", "")

    # load linter findings for injection
    linter_file = index_dir / "linter_baseline.json"
    linter_findings = []
    if linter_file.exists():
        try:
            ldata = json.loads(linter_file.read_text(encoding="utf-8"))
            linter_findings = ldata.get("ruff", []) + ldata.get("bandit", [])
        except Exception:
            pass

    console.print(Panel(
        f"[bold cyan]Phase 2: Retrieval[/bold cyan]\n"
        f"Queries: [dim]{queries}[/dim]\n"
        f"Teams:   [green]{', '.join(active_teams)}[/green]",
        expand=False
    ))

    # ── load BM25 once ────────────────────────────────────────────────────────
    bm25_result = load_bm25(index_dir)

    # ── run all retrieval strategies per query ────────────────────────────────
    all_hits: list[dict] = []
    query_confidences: list[dict] = []

    for query in queries:
        console.print(f"  [dim]Searching: '{query}'[/dim]")
        query_hits = []

        # 1. semantic search
        sem_hits = semantic_search(query, index_dir, proj_hash, embed_model, top_k)
        query_hits.extend(sem_hits)

        # 2. BM25 keyword search
        if bm25_result:
            bm25, corpus = bm25_result
            bm25_results = bm25.search(query, top_k)
            for idx, score in bm25_results:
                doc = corpus[idx]
                # normalize BM25 score to 0-1 range approximately
                normalized = min(score / 20.0, 1.0)
                query_hits.append({
                    "chunk_id":   doc["id"],
                    "text":       doc["text"],
                    "rel_path":   doc.get("rel_path", ""),
                    "start_line": 0,
                    "type":       "bm25",
                    "score":      round(normalized, 4),
                    "source":     "bm25",
                })

        # 3. symbol search
        sym_hits = symbol_search(query, index_meta, top_k=5)
        query_hits.extend(sym_hits)

        # assess confidence for this query
        conf = assess_retrieval_confidence(query_hits, query, threshold)
        query_confidences.append({"query": query, **conf})
        if conf.get("warning"):
            console.print(f"  [yellow]⚠ {conf['warning']}[/yellow]")

        all_hits.extend(query_hits)

    # ── merge all hits ────────────────────────────────────────────────────────
    merged = merge_results(all_hits, top_k * 2)

    # ── adjacency search ──────────────────────────────────────────────────────
    retrieved_paths = {h["rel_path"] for h in merged}
    adj_hits = adjacency_search(retrieved_paths, index_meta)
    merged.extend(adj_hits)
    merged = merge_results(merged, top_k * 2)

    # ── build per-team bundles ────────────────────────────────────────────────
    results = {}

    for team_name in active_teams:
        team_cfg       = config.get(team_name, {})
        generator_model = team_cfg.get("generator", "qwen2.5:7b")

        # apply token budget for this team's generator
        budgeted_chunks, tokens_used = apply_token_budget(
            merged, generator_model, config, budget_ratio
        )

        # build context bundle string
        bundle = build_context_bundle(
            budgeted_chunks, index_meta, linter_findings, team_name
        )

        # coverage report
        examined_files = list({c["rel_path"] for c in budgeted_chunks})
        all_files      = [f["rel_path"] for f in index_meta.get("files", [])]
        not_retrieved  = [f for f in all_files if f not in examined_files]

        results[team_name] = {
            "bundle":          bundle,
            "chunks":          budgeted_chunks,
            "tokens_used":     tokens_used,
            "generator_model": generator_model,
            "coverage": {
                "files_examined":    examined_files,
                "files_not_retrieved": not_retrieved[:20],  # cap list
                "n_chunks":          len(budgeted_chunks),
                "tokens_used":       tokens_used,
            },
            "query_confidences": query_confidences,
        }

    # ── second pass: collect missing_context from previous session ────────────
    # (used in continuation — previous Generator outputs may flag needed files)
    # This will be populated by phase3 after teams run

    # ── display summary ───────────────────────────────────────────────────────
    table = Table(title="Retrieval Summary", show_header=True)
    table.add_column("Team",      style="cyan")
    table.add_column("Chunks",    justify="right")
    table.add_column("Tokens",    justify="right")
    table.add_column("Files",     justify="right")
    table.add_column("Top Score", justify="right")

    for team_name, result in results.items():
        top_score = max((c["score"] for c in result["chunks"]), default=0)
        table.add_row(
            team_name,
            str(result["coverage"]["n_chunks"]),
            str(result["tokens_used"]),
            str(len(result["coverage"]["files_examined"])),
            f"{top_score:.0%}",
        )

    console.print(table)

    # warn if any query had low confidence
    low_conf = [q for q in query_confidences if q["level"] == "low"]
    if low_conf:
        console.print(f"  [yellow]⚠ {len(low_conf)} queries had low retrieval confidence. "
                      f"Results may be incomplete.[/yellow]")

    console.print(f"\n[bold green]✓ Phase 2 complete.[/bold green]\n")
    return results


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from core.config_loader import load_config
    from phases.phase0_indexer import run_indexer
    from phases.phase1_planner import run_planner

    if len(sys.argv) < 3:
        print("Usage: python phase2_retrieval.py <project_path> <question>")
        sys.exit(1)

    project_path = sys.argv[1]
    question     = sys.argv[2]

    cfg        = load_config()
    index_meta = run_indexer(project_path, cfg)
    plan       = run_planner(question, index_meta, cfg)
    results    = run_retrieval(plan, index_meta, cfg)

    for team, result in results.items():
        print(f"\n{'='*60}")
        print(f"TEAM: {team}")
        print(f"Chunks: {result['coverage']['n_chunks']}")
        print(f"Tokens: {result['tokens_used']}")
        print(f"Files examined: {result['coverage']['files_examined'][:5]}")
        print(f"\nBundle preview (first 500 chars):")
        print(result["bundle"][:500])
