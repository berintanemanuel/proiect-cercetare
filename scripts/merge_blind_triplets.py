"""Validate, expand, and merge workspace-isolated blind triplets into data/context_triplets.json."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.taxonomy import FALLACY_TO_SCHEME

REQUIRED_FIELDS = (
    "triplet_id",
    "fallacy_type",
    "domain",
    "argument",
    "supporting_context",
    "undermining_context",
)


def load_blind_triplets(source: Path) -> list[dict]:
    """Load compact blind triplet records from a JSON file or directory of batch JSON files."""
    if source.is_dir():
        records: list[dict] = []
        for batch_file in sorted(source.glob("*.json")):
            batch = json.loads(batch_file.read_text(encoding="utf-8"))
            if not isinstance(batch, list):
                raise ValueError(f"Expected a JSON list in {batch_file}")
            records.extend(batch)
        return records
    if source.is_file():
        data = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON list in {source}")
        return data
    raise FileNotFoundError(f"Blind triplets source not found: {source}")


def validate_and_expand_blind_triplets(
    raw_triplets: list[dict],
    existing_triplet_ids: set[str] | None = None,
    split_name: str = "blind_v2",
) -> tuple[list[dict], dict]:
    """Validate compact blind triplet objects and expand each into bare/supporting/undermining items."""
    existing = set(existing_triplet_ids or ())
    seen_ids: set[str] = set()
    expanded: list[dict] = []
    class_counts: Counter[str] = Counter()
    domains: set[str] = set()
    sup_word_counts: list[int] = []
    und_word_counts: list[int] = []
    abs_deltas: list[int] = []

    for idx, rec in enumerate(raw_triplets):
        if not isinstance(rec, dict):
            raise ValueError(f"Record #{idx} is not a JSON object")
        for field in REQUIRED_FIELDS:
            val = str(rec.get(field) or "").strip()
            if not val:
                raise ValueError(f"Record #{idx} missing required field '{field}'")

        tid = str(rec["triplet_id"]).strip()
        if tid in existing:
            raise ValueError(f"Triplet ID '{tid}' already exists in original dataset")
        if tid in seen_ids:
            raise ValueError(f"Duplicate triplet_id '{tid}' in blind batch")
        seen_ids.add(tid)

        fallacy_type = str(rec["fallacy_type"]).strip()
        if fallacy_type not in FALLACY_TO_SCHEME:
            raise ValueError(f"Unknown fallacy_type '{fallacy_type}' in triplet '{tid}'")
        scheme_id = FALLACY_TO_SCHEME[fallacy_type]

        domain = str(rec["domain"]).strip()
        argument = str(rec["argument"]).strip()
        sup_ctx = str(rec["supporting_context"]).strip()
        und_ctx = str(rec["undermining_context"]).strip()

        class_counts[fallacy_type] += 1
        domains.add(domain)
        sup_w = len(sup_ctx.split())
        und_w = len(und_ctx.split())
        sup_word_counts.append(sup_w)
        und_word_counts.append(und_w)
        abs_deltas.append(abs(und_w - sup_w))

        base = {
            "triplet_id": tid,
            "scheme_id": scheme_id,
            "fallacy_type": fallacy_type,
            "domain": domain,
            "split": split_name,
            "argument": argument,
        }
        expanded.extend(
            [
                {
                    "id": f"{tid}_bare",
                    **base,
                    "condition": "bare",
                    "context": "",
                    "true_label": "Not Enough Context",
                },
                {
                    "id": f"{tid}_supporting",
                    **base,
                    "condition": "supporting",
                    "context": sup_ctx,
                    "true_label": "Valid",
                },
                {
                    "id": f"{tid}_undermining",
                    **base,
                    "condition": "undermining",
                    "context": und_ctx,
                    "true_label": fallacy_type,
                },
            ]
        )

    n = len(raw_triplets)
    summary = {
        "num_triplets": n,
        "num_items": len(expanded),
        "per_class_counts": dict(sorted(class_counts.items())),
        "unique_domains": len(domains),
        "mean_sup_words": round(sum(sup_word_counts) / n, 1) if n else 0.0,
        "mean_und_words": round(sum(und_word_counts) / n, 1) if n else 0.0,
        "max_abs_word_delta": max(abs_deltas) if abs_deltas else 0,
    }
    return expanded, summary


def merge_blind_triplets(
    triplets_path: Path = PROJECT_ROOT / "data" / "context_triplets.json",
    blind_source: Path = PROJECT_ROOT / "data" / "blind_triplets_batches",
    output_path: Path | None = None,
) -> dict:
    """Tag original triplets as 'original_v1' and merge validated 'blind_v2' triplets idempotently."""
    existing_items = json.loads(triplets_path.read_text(encoding="utf-8"))
    original_items: list[dict] = []
    original_tids: set[str] = set()
    for item in existing_items:
        split = item.get("split", "original_v1")
        if split != "original_v1":
            continue
        tagged = dict(item)
        tagged["split"] = "original_v1"
        original_items.append(tagged)
        original_tids.add(str(tagged["triplet_id"]))

    raw_blind = load_blind_triplets(blind_source)
    blind_items, blind_summary = validate_and_expand_blind_triplets(
        raw_blind,
        existing_triplet_ids=original_tids,
        split_name="blind_v2",
    )

    merged = original_items + blind_items
    target = output_path or triplets_path
    target.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "original_v1_triplets": len(original_tids),
        "original_v1_items": len(original_items),
        "blind_v2_triplets": blind_summary["num_triplets"],
        "blind_v2_items": blind_summary["num_items"],
        "total_triplets": len(original_tids) + blind_summary["num_triplets"],
        "total_items": len(merged),
        "blind_audit": blind_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge blind counterfactual triplets into context_triplets.json.")
    parser.add_argument(
        "--triplets-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "context_triplets.json",
        help="Path to existing context_triplets.json",
    )
    parser.add_argument(
        "--blind-source",
        type=Path,
        default=PROJECT_ROOT / "data" / "blind_triplets_batches",
        help="Path to blind triplets JSON file or directory of batch files",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Optional output path (defaults to updating --triplets-path in place)",
    )
    args = parser.parse_args()

    report = merge_blind_triplets(args.triplets_path, args.blind_source, args.output_path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
