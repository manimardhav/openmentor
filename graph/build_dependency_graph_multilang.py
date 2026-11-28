"""
build_dependency_graph_multilang.py — language-agnostic version of
build_dependency_graph.py. Works on any language listed in
language_config.py, instead of only Python.

WHY THIS EXISTS: the original build_dependency_graph.py used Python's
built-in `ast` module, which can only ever understand Python syntax. This
version uses tree-sitter instead — a parser that supports hundreds of
languages — so adding a new language is a config change, not a rewrite.

SETUP (one-time):
    pip install tree-sitter tree-sitter-language-pack

Output format is UNCHANGED from the original script — same
data/graph_metrics.csv columns (file_path, betweenness, pagerank, degree,
repo_name) — so nothing downstream (Member 1's scoring code) needs to
change at all. This script is a drop-in upgrade, not a new pipeline.
"""

import argparse
import csv
import re
from pathlib import Path

import networkx as nx
from tree_sitter import Query, QueryCursor
from tree_sitter_language_pack import get_parser

from repo_config import FINAL_REPOS, CLONE_DIR, OUTPUT_DIR
from language_config import LANGUAGES, IGNORE_DIRS

# Cache parsers and compiled queries per language so we don't rebuild them
# for every single file (parsing setup has real overhead at this scale).
_parser_cache = {}
_query_cache = {}


def get_cached_parser(ts_name: str):
    if ts_name not in _parser_cache:
        _parser_cache[ts_name] = get_parser(ts_name)
    return _parser_cache[ts_name]


def get_cached_query(ts_name: str, query_str: str, parser):
    key = ts_name
    if key not in _query_cache:
        _query_cache[key] = Query(parser.language, query_str)
    return _query_cache[key]


def find_code_files(repo_root: Path):
    """Walks the repo, returns every file whose extension is in LANGUAGES."""
    for path in repo_root.rglob("*"):
        if not path.is_file():
            continue
        # only look at the path RELATIVE to the repo: an absolute root may sit
        # under a parent folder that happens to be named build/test/out/etc.
        if any(part in IGNORE_DIRS for part in path.relative_to(repo_root).parts):
            continue
        if path.suffix in LANGUAGES:
            yield path


def extract_imports(file_path: Path) -> list[str]:
    """
    Returns the raw import target strings found in one file (e.g. "os",
    "./utils", "<iostream>") — NOT yet resolved to an actual file. Works
    for any language configured in language_config.py.
    """
    config = LANGUAGES.get(file_path.suffix)
    if config is None:
        return []

    try:
        source = file_path.read_bytes()
        parser = get_cached_parser(config["ts_name"])
        tree = parser.parse(source)
        query = get_cached_query(config["ts_name"], config["import_query"], parser)
        cursor = QueryCursor(query)
        captures = cursor.captures(tree.root_node)
    except Exception:
        return []  # unparseable file (syntax error, binary, etc.) — skip it

    results = []
    for name, nodes in captures.items():
        if name != "module":
            continue
        for node in nodes:
            text = node.text.decode(errors="ignore")
            # strip quotes commonly left by string literal nodes (Go, PHP,
            # C/C++ <angle> or "quoted" includes)
            text = text.strip("'\"<>")
            results.append(text)
    return results


def module_parts_for(file_path: Path, repo_root: Path) -> tuple:
    parts = file_path.relative_to(repo_root).with_suffix("").parts
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return parts


def build_dotted_suffix_index(code_files: list[Path], repo_root: Path) -> dict:
    """Same right-aligned suffix matching the Python-only version used,
    generalized — works equally for Python's "pkg.mod" and Java's
    "com.example.Foo" style dotted imports."""
    index = {}
    for f in code_files:
        parts = module_parts_for(f, repo_root)
        for start in range(len(parts)):
            index.setdefault(parts[start:], f)
    return index


def resolve_dotted(import_text: str, suffix_index: dict):
    imp_parts = tuple(p for p in import_text.split(".") if p)
    for length in range(len(imp_parts), 0, -1):
        match = suffix_index.get(imp_parts[:length])
        if match:
            return match
    return None


def resolve_path(import_text: str, source_file: Path, repo_root: Path,
                  path_extensions: list[str], all_files_set: set):
    """
    Resolves a path-style import (relative paths, local headers) against
    the filesystem, relative to the IMPORTING file's own folder — the same
    way a real compiler/bundler would.
    """
    if not import_text.startswith((".", "/")):
        # Likely a third-party package (npm package, system header like
        # <vector>, a Go module path like "github.com/x/y") rather than a
        # same-repo file — nothing to resolve to, and that's correct/expected.
        return None

    base = (source_file.parent / import_text).resolve()
    candidates = [base]
    for ext in path_extensions:
        if ext.startswith("/"):
            candidates.append(Path(str(base) + ext))
        else:
            candidates.append(base.with_suffix(ext))

    for candidate in candidates:
        if candidate in all_files_set:
            return candidate
    return None



def read_go_module(repo_root: Path):
    """Module path from go.mod (e.g. 'helm.sh/helm/v4'), or None."""
    gomod = repo_root / "go.mod"
    if not gomod.exists():
        return None
    m = re.search(r"^module\s+(\S+)", gomod.read_text(errors="ignore"), re.M)
    return m.group(1) if m else None


def build_go_dir_index(code_files: list, repo_root: Path) -> dict:
    """relative package dir -> [non-test .go files in it]. Go imports name a
    PACKAGE (a directory), not a file, so an import creates an edge to every
    source file in that directory."""
    index = {}
    for f in code_files:
        if f.suffix == ".go" and not f.name.endswith("_test.go"):
            index.setdefault(f.parent.relative_to(repo_root).as_posix(), []).append(f)
    return index


def resolve_go(import_text: str, go_module, go_dir_index: dict) -> list:
    if not go_module or not import_text.startswith(go_module):
        return []  # stdlib or third-party: correctly not a same-repo edge
    rel = import_text[len(go_module):].strip("/")
    return go_dir_index.get(rel, [])


def resolve_workspace_alias(import_text: str, repo_root: Path, all_files_set: set):
    """pnpm/yarn monorepos (vuejs/core): '@vue/shared' -> packages/shared/src/index.ts."""
    if not import_text.startswith("@vue/"):
        return None
    cand = repo_root / "packages" / import_text.split("/", 1)[1] / "src" / "index.ts"
    return cand if cand in all_files_set else None


def build_graph_for_repo(repo_root: Path) -> nx.DiGraph:
    graph = nx.DiGraph()
    # BUGFIX: resolve_path() returns ABSOLUTE paths (Path.resolve()), but
    # rglob() on a relative root yields RELATIVE ones, so `candidate in
    # all_files_set` was never True for any path-style language (JS/TS/Go)
    # -> 0 edges for express/helm/vue. Making the root absolute fixes it.
    repo_root = repo_root.resolve()
    code_files = list(find_code_files(repo_root))
    go_module = read_go_module(repo_root)
    go_dir_index = build_go_dir_index(code_files, repo_root)
    all_files_set = set(code_files)

    dotted_index = build_dotted_suffix_index(code_files, repo_root)

    for f in code_files:
        graph.add_node(str(f.relative_to(repo_root)))

    language_coverage = {}  # for the printed summary at the end

    for f in code_files:
        config = LANGUAGES[f.suffix]
        language_coverage[config["ts_name"]] = language_coverage.get(config["ts_name"], 0) + 1
        source_id = str(f.relative_to(repo_root))

        for imp in extract_imports(f):
            if f.suffix == ".go":
                targets = resolve_go(imp, go_module, go_dir_index)
            elif config["style"] == "dotted":
                t = resolve_dotted(imp, dotted_index)
                targets = [t] if t is not None else []
            else:
                t = resolve_path(imp, f, repo_root, config.get("path_extensions", []), all_files_set)
                if t is None:
                    t = resolve_workspace_alias(imp, repo_root, all_files_set)
                targets = [t] if t is not None else []

            for target in targets:
                target_id = str(target.relative_to(repo_root))
                if target_id != source_id:
                    graph.add_edge(source_id, target_id)

    return graph, language_coverage


def compute_metrics(graph: nx.DiGraph) -> dict:
    if graph.number_of_nodes() == 0:
        return {}
    betweenness = nx.betweenness_centrality(graph)
    pagerank = nx.pagerank(graph) if graph.number_of_edges() > 0 else {n: 0 for n in graph.nodes}
    degree = dict(graph.degree())
    return {
        node: {
            "betweenness": betweenness.get(node, 0.0),
            "pagerank": pagerank.get(node, 0.0),
            "degree": degree.get(node, 0),
        }
        for node in graph.nodes
    }


def export_graph_metrics_csv(all_rows: list[dict], output_path: Path):
    fieldnames = ["file_path", "betweenness", "pagerank", "degree", "repo_name"]
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Wrote {len(all_rows)} rows to {output_path}")


def export_graph_edges_csv(all_edges: list[dict], output_path: Path):
    """
    Raw, un-aggregated edge list — for anyone (e.g. a visual 'which files
    connect to which' feature) who needs the actual connections, not just
    the collapsed centrality numbers. One row per import relationship.
    """
    fieldnames = ["source_file", "target_file", "repo_name"]
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_edges)
    print(f"Wrote {len(all_edges)} rows to {output_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated repos to rebuild; other repos' rows in the CSVs are kept as-is")
    only = {r for r in ap.parse_args().only.split(",") if r}

    all_rows = []
    all_edges = []

    for repo_name in FINAL_REPOS:
        if only and repo_name not in only:
            continue
        repo_root = Path(CLONE_DIR) / repo_name.split("/")[-1]
        if not repo_root.exists():
            print(f"Skipping {repo_name} — not cloned yet (run clone_repos.py first).")
            continue

        print(f"Building graph for {repo_name} (multi-language) ...")
        graph, language_coverage = build_graph_for_repo(repo_root)
        metrics = compute_metrics(graph)

        for file_path, m in metrics.items():
            all_rows.append({
                "file_path": file_path,
                "betweenness": round(m["betweenness"], 6),
                "pagerank": round(m["pagerank"], 6),
                "degree": m["degree"],
                "repo_name": repo_name,
            })

        for source, target in graph.edges():
            all_edges.append({
                "source_file": source,
                "target_file": target,
                "repo_name": repo_name,
            })

        langs_str = ", ".join(f"{lang}: {count} files" for lang, count in sorted(language_coverage.items()))
        print(f"  {graph.number_of_nodes()} files, {graph.number_of_edges()} edges — languages seen: {langs_str or 'none'}")

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(exist_ok=True)
    if only:  # merge: keep every other repo's existing rows untouched
        import pandas as pd
        for name, rows in (("graph_metrics.csv", all_rows), ("graph_edges.csv", all_edges)):
            old = pd.read_csv(output_dir / name)
            old = old[~old["repo_name"].isin(only)]
            rows = old.to_dict("records") + rows
            (export_graph_metrics_csv if name == "graph_metrics.csv" else export_graph_edges_csv)(rows, output_dir / name)
        return
    export_graph_metrics_csv(all_rows, output_dir / "graph_metrics.csv")
    export_graph_edges_csv(all_edges, output_dir / "graph_edges.csv")


if __name__ == "__main__":
    main()