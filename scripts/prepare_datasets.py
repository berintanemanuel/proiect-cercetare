"""Download and build CoCoLoFa, MAFALDA, and Scheme Foils benchmark datasets."""

import argparse
from html import unescape
import json
from pathlib import Path
import random
import re
import urllib.request

COCOLOFA_TEST_URL = "https://raw.githubusercontent.com/Crowd-AI-Lab/cocolofa/main/test.json"

COCOLOFA_LABEL_MAP = {
    "appeal to authority": "Appeal to Authority",
    "appeal to majority": "Appeal to Majority",
    "appeal to nature": "Appeal to Nature",
    "appeal to tradition": "Appeal to Tradition",
    "appeal to worse problems": "Appeal to Worse Problems",
    "false dilemma": "False Dilemma",
    "hasty generalization": "Hasty Generalization",
    "slippery slope": "Slippery Slope",
    "none": "Valid",
}


def clean_html(raw_html: str) -> str:
    """Strip HTML tags and normalize whitespace."""
    text = re.sub(r"<[^>]+>", " ", raw_html)
    text = unescape(text)
    return " ".join(text.split())


def _load_cocolofa_articles(source_path: str | None = None) -> list[dict]:
    """Load raw CoCoLoFa article JSON from a local path or the official GitHub URL."""
    if source_path:
        return json.loads(Path(source_path).read_text(encoding="utf-8"))
    req = urllib.request.Request(COCOLOFA_TEST_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_cocolofa_articles(
    articles: list[dict],
    max_body_chars: int = 600,
    include_parent_field: bool = False,
) -> list[dict]:
    """Convert raw CoCoLoFa article JSON records into standardized evaluation items."""
    items: list[dict] = []
    for art in articles:
        title = art.get("title", "").strip()
        body = clean_html(art.get("content", ""))
        if max_body_chars and len(body) > max_body_chars:
            body = body[:max_body_chars].rsplit(" ", 1)[0] + "..."

        comments_by_id = {
            str(c["id"]): c["comment"].strip() for c in art.get("comments", [])
        }

        for c in art.get("comments", []):
            raw_f = c.get("fallacy", "").strip().lower()
            if raw_f not in COCOLOFA_LABEL_MAP:
                continue

            canon_label = COCOLOFA_LABEL_MAP[raw_f]
            ctx = f'News Article: "{title}". Excerpt: {body}'
            resp_to = str(c.get("respond_to", "")).strip()
            parent_comment = comments_by_id.get(resp_to, "") if resp_to else ""
            if parent_comment:
                ctx += f' | Replying to comment: "{parent_comment}"'

            item = {
                "id": f"cocolofa_{c['id']}",
                "news_id": art["id"],
                "condition": "benchmark",
                "domain": "news_comments",
                "argument": c["comment"].strip(),
                "context": ctx,
                "true_label": canon_label,
                "raw_fallacy": raw_f,
            }
            if include_parent_field:
                item["parent_comment"] = parent_comment
            items.append(item)
    return items


def build_cocolofa_sample(
    output_path: str = "data/cocolofa_sample.json",
    seed: int = 42,
    fallacy_per_class: int = 18,
    valid_count: int = 56,
    source_path: str | None = None,
) -> list[dict]:
    """Build the stratified 200-instance CoCoLoFa sample (18 per fallacy + 56 Valid).

    Draws the original 100-item base sample first (11 per fallacy + 12 Valid) so existing
    cached evaluations remain identical, then appends deterministic extra samples.
    """
    articles = _load_cocolofa_articles(source_path=source_path)
    all_items = parse_cocolofa_articles(articles, max_body_chars=600, include_parent_field=False)
    by_label: dict[str, list[dict]] = {label: [] for label in COCOLOFA_LABEL_MAP.values()}
    for item in all_items:
        by_label[item["true_label"]].append(item)

    rng = random.Random(seed)
    sampled: list[dict] = []
    base_ids: set[str] = set()
    for label in sorted(by_label.keys()):
        base_k = 12 if label == "Valid" else 11
        chosen = rng.sample(by_label[label], base_k)
        sampled.extend(chosen)
        base_ids.update(item["id"] for item in chosen)

    for label in sorted(by_label.keys()):
        base_k = 12 if label == "Valid" else 11
        target_k = valid_count if label == "Valid" else fallacy_per_class
        extra_k = max(0, target_k - base_k)
        if extra_k > 0:
            remaining = [item for item in by_label[label] if item["id"] not in base_ids]
            sampled.extend(rng.sample(remaining, extra_k))

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(sampled, indent=2, ensure_ascii=False), encoding="utf-8")
    return sampled


def build_cocolofa_full_test(
    output_path: str = "data/cocolofa_full_test.json",
    source_path: str | None = None,
    max_body_chars: int = 1500,
) -> list[dict]:
    """Build the complete official CoCoLoFa test split (798 items: 481 fallacies + 317 Valid)."""
    articles = _load_cocolofa_articles(source_path=source_path)
    items = parse_cocolofa_articles(
        articles,
        max_body_chars=max_body_chars,
        include_parent_field=True,
    )
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    return items


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build benchmark datasets under data/.")
    parser.add_argument("--cocolofa-source", type=str, default=None, help="Optional local CoCoLoFa test.json path")
    parser.add_argument("--cocolofa-sample", action="store_true", help="Rebuild data/cocolofa_sample.json (N=200)")
    parser.add_argument("--cocolofa-full", action="store_true", help="Build data/cocolofa_full_test.json (N=798)")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    run_sample = args.cocolofa_sample or not args.cocolofa_full
    if run_sample:
        sample_path = project_root / "data" / "cocolofa_sample.json"
        items = build_cocolofa_sample(str(sample_path), source_path=args.cocolofa_source)
        print(f"Saved {len(items)} CoCoLoFa sample instances to {sample_path}")
    if args.cocolofa_full:
        full_path = project_root / "data" / "cocolofa_full_test.json"
        full_items = build_cocolofa_full_test(str(full_path), source_path=args.cocolofa_source)
        print(f"Saved {len(full_items)} CoCoLoFa full test instances to {full_path}")
