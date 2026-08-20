"""Parse dbt manifest.json + catalog.json into RAG-ready chunk documents.

Usage:
    python parse_dbt_artifacts.py target/manifest.json target/catalog.json chunks.json

Each output record has:
    id        -> dbt unique_id, reused as the Chroma document id
    text      -> the chunk body to embed
    metadata  -> flat dict for Chroma `where` filtering
"""

import json
import sys


def short_name(unique_id: str) -> str:
    return unique_id.split(".")[-1]


def derive_layer(node: dict) -> str:
    path = node.get("original_file_path", "") or ""
    fqn = node.get("fqn", [])
    haystack = path.lower() + " " + " ".join(fqn).lower()
    if "staging" in haystack or short_name(node["unique_id"]).startswith("stg_"):
        return "staging"
    if "mart" in haystack or "dbt_dp" in (node.get("schema") or "").lower():
        return "marts"
    return "other"


def build_chunks(manifest: dict, catalog: dict) -> list[dict]:
    chunks = []
    child_map = manifest.get("child_map", {})

    for uid, node in manifest["nodes"].items():
        if node.get("resource_type") != "model":
            continue

        cat = catalog.get("nodes", {}).get(uid, {})
        cat_cols = cat.get("columns", {})
        man_cols = node.get("columns", {})

        lines = []
        lines.append(f"Model: {node['name']}")
        layer = derive_layer(node)
        mat = node.get("config", {}).get("materialized", "view")
        lines.append(f"Layer: {layer} | Materialized as: {mat}")
        lines.append(f"Schema: {node.get('schema', '')}")

        tags = node.get("tags") or node.get("config", {}).get("tags") or []
        if tags:
            lines.append(f"Tags: {', '.join(tags)}")

        desc = (node.get("description") or "").strip()
        lines.append(f"Description: {desc if desc else '(no description)'}")

        upstream = sorted(
            short_name(u) for u in node.get("depends_on", {}).get("nodes", [])
            if u.startswith(("model.", "source."))
        )
        if upstream:
            lines.append(f"Upstream dependencies: {', '.join(upstream)}")

        downstream = sorted(
            short_name(c) for c in child_map.get(uid, [])
            if c.startswith("model.")
        )
        if downstream:
            lines.append(f"Downstream dependents: {', '.join(downstream)}")

        stats = cat.get("stats", {})
        row_count = stats.get("row_count", {}).get("value")
        if row_count is not None:
            lines.append(f"Row count: {int(row_count):,}")

        lines.append("Columns:")
        seen = set()
        for col_name, cat_col in cat_cols.items():
            key = col_name.lower()
            seen.add(key)
            man_col = man_cols.get(col_name) or man_cols.get(key) or {}
            col_desc = (man_col.get("description") or "").strip()
            dtype = cat_col.get("type", "")
            suffix = col_desc if col_desc else "(undocumented)"
            lines.append(f"- {key} ({dtype}): {suffix}")
        for col_name, man_col in man_cols.items():
            if col_name.lower() not in seen:
                col_desc = (man_col.get("description") or "").strip()
                lines.append(f"- {col_name.lower()} (not in warehouse): {col_desc}")

        chunks.append({
            "id": uid,
            "text": "\n".join(lines),
            "metadata": {
                "model": node["name"],
                "layer": layer,
                "materialized": mat,
                "schema": node.get("schema", ""),
                "tags": ",".join(tags),
                "n_columns": len(cat_cols) or len(man_cols),
            },
        })
    return chunks


def main():
    manifest_path, catalog_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    with open(catalog_path, encoding="utf-8") as f:
        catalog = json.load(f)

    chunks = build_chunks(manifest, catalog)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2)

    print(f"Wrote {len(chunks)} model chunks to {out_path}")
    layers = {}
    for c in chunks:
        layers[c["metadata"]["layer"]] = layers.get(c["metadata"]["layer"], 0) + 1
    print(f"By layer: {layers}")


if __name__ == "__main__":
    main()
