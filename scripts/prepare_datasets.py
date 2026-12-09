"""Download and build CoCoLoFa and Scheme Foils benchmark datasets."""

import argparse
import csv
from html import unescape
import io
import json
from pathlib import Path
import random
import re
import sys
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.taxonomy import FALLACY_TO_SCHEME

COCOLOFA_TEST_URL = "https://raw.githubusercontent.com/Crowd-AI-Lab/cocolofa/main/test.json"
COCOLOFA_DEV_URL = "https://raw.githubusercontent.com/Crowd-AI-Lab/cocolofa/main/dev.json"
COCOLOFA_TRAIN_URL = "https://raw.githubusercontent.com/Crowd-AI-Lab/cocolofa/main/train.json"
SCHEME_FOILS_COCOLOFA_URL = (
    "https://raw.githubusercontent.com/fine2006/the-concealment-hypothesis/main/cocolofa_task5_final.csv"
)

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


def _load_cocolofa_articles(
    source_path: str | None = None,
    default_url: str = COCOLOFA_TEST_URL,
) -> list[dict]:
    """Load raw CoCoLoFa article JSON from a local path or the official GitHub URL."""
    if source_path:
        return json.loads(Path(source_path).read_text(encoding="utf-8"))
    req = urllib.request.Request(default_url, headers={"User-Agent": "Mozilla/5.0"})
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
    articles = _load_cocolofa_articles(source_path=source_path, default_url=COCOLOFA_TEST_URL)
    items = parse_cocolofa_articles(
        articles,
        max_body_chars=max_body_chars,
        include_parent_field=True,
    )
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    return items


def build_cocolofa_dev(
    output_path: str = "data/cocolofa_dev.json",
    source_path: str | None = None,
    max_body_chars: int = 1500,
) -> list[dict]:
    """Build the complete official CoCoLoFa dev split (1,538 items: 927 fallacies + 611 Valid)."""
    articles = _load_cocolofa_articles(source_path=source_path, default_url=COCOLOFA_DEV_URL)
    items = parse_cocolofa_articles(
        articles,
        max_body_chars=max_body_chars,
        include_parent_field=True,
    )
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    return items


def build_cocolofa_train(
    output_path: str = "data/cocolofa_train.json",
    source_path: str | None = None,
    max_body_chars: int = 1500,
) -> list[dict]:
    """Build the complete official CoCoLoFa train split (5,370 items: 3,168 fallacies + 2,202 Valid)."""
    articles = _load_cocolofa_articles(source_path=source_path, default_url=COCOLOFA_TRAIN_URL)
    items = parse_cocolofa_articles(
        articles,
        max_body_chars=max_body_chars,
        include_parent_field=True,
    )
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    return items


def build_cocolofa_dev_sample(
    output_path: str = "data/cocolofa_dev_sample.json",
    source_path: str | None = None,
    seed: int = 42,
    fallacy_per_class: int = 40,
    valid_count: int = 200,
    max_body_chars: int = 1500,
) -> list[dict]:
    """Build a deterministic stratified subset of CoCoLoFa dev (default N=520: 40/class + 200 Valid)."""
    articles = _load_cocolofa_articles(source_path=source_path, default_url=COCOLOFA_DEV_URL)
    all_items = parse_cocolofa_articles(
        articles,
        max_body_chars=max_body_chars,
        include_parent_field=True,
    )
    by_label: dict[str, list[dict]] = {label: [] for label in COCOLOFA_LABEL_MAP.values()}
    for item in all_items:
        by_label[item["true_label"]].append(item)

    rng = random.Random(seed)
    sampled: list[dict] = []
    for label in sorted(by_label.keys()):
        target_k = valid_count if label == "Valid" else fallacy_per_class
        sampled.extend(rng.sample(by_label[label], target_k))

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(sampled, indent=2, ensure_ascii=False), encoding="utf-8")
    return sampled


def parse_scheme_foils_csv(csv_text: str) -> list[dict]:
    """Parse Scheme Foils cocolofa_task5_final.csv into standardized matched-valid items.

    Follows the official Scheme Foils release protocol: retains all rows without filtering
    on judge_overall, keyed uniquely by (fallacy_type, id), with allow_abstention=False.
    """
    items: list[dict] = []
    reader = csv.DictReader(io.StringIO(csv_text))
    for row in reader:
        raw_f = str(row.get("fallacy_type") or "").strip().lower()
        if raw_f not in COCOLOFA_LABEL_MAP or raw_f == "none":
            continue
        matched_class = COCOLOFA_LABEL_MAP[raw_f]
        scheme_id = FALLACY_TO_SCHEME[matched_class]
        row_id = str(row.get("id") or "").strip()
        slug = raw_f.replace(" ", "_")
        items.append(
            {
                "id": f"sf_cocolofa_{slug}_{row_id}",
                "source_row_id": row_id,
                "condition": "scheme_foil_matched",
                "domain": "scheme_foils_cocolofa",
                "scheme_id": scheme_id,
                "matched_fallacy_class": matched_class,
                "argument": str(row.get("generated") or "").strip(),
                "context": "",
                "allow_abstention": False,
                "true_label": "Valid",
                "judge_register": str(row.get("judge_register") or "").strip(),
                "judge_overall": str(row.get("judge_overall") or "").strip(),
            }
        )
    return items


def build_scheme_foils_cocolofa(
    output_path: str = "data/scheme_foils_cocolofa.json",
    source_path: str | None = None,
) -> list[dict]:
    """Download or read Scheme Foils CoCoLoFa matched negatives (N=655) and save standardized JSON."""
    if source_path:
        csv_text = Path(source_path).read_text(encoding="utf-8")
    else:
        req = urllib.request.Request(SCHEME_FOILS_COCOLOFA_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            csv_text = resp.read().decode("utf-8")

    items = parse_scheme_foils_csv(csv_text)
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    return items


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build benchmark datasets under data/.")
    parser.add_argument("--cocolofa-source", type=str, default=None, help="Optional local CoCoLoFa test.json path")
    parser.add_argument("--cocolofa-dev-source", type=str, default=None, help="Optional local CoCoLoFa dev.json path")
    parser.add_argument("--cocolofa-train-source", type=str, default=None, help="Optional local CoCoLoFa train.json path")
    parser.add_argument("--cocolofa-sample", action="store_true", help="Rebuild data/cocolofa_sample.json (N=200)")
    parser.add_argument("--cocolofa-full", action="store_true", help="Build data/cocolofa_full_test.json (N=798)")
    parser.add_argument("--cocolofa-dev", action="store_true", help="Build data/cocolofa_dev.json (N=1538)")
    parser.add_argument("--cocolofa-dev-sample", action="store_true", help="Build data/cocolofa_dev_sample.json (N=520)")
    parser.add_argument("--cocolofa-train", action="store_true", help="Build data/cocolofa_train.json (N=5370)")
    parser.add_argument("--scheme-foils", action="store_true", help="Build data/scheme_foils_cocolofa.json (N=655)")
    parser.add_argument("--scheme-foils-source", type=str, default=None, help="Optional local cocolofa_task5_final.csv path")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    run_sample = args.cocolofa_sample or not (
        args.cocolofa_full or args.cocolofa_dev or args.cocolofa_dev_sample or args.cocolofa_train or args.scheme_foils
    )
    if run_sample:
        sample_path = project_root / "data" / "cocolofa_sample.json"
        items = build_cocolofa_sample(str(sample_path), source_path=args.cocolofa_source)
        print(f"Saved {len(items)} CoCoLoFa sample instances to {sample_path}")
    if args.cocolofa_full:
        full_path = project_root / "data" / "cocolofa_full_test.json"
        full_items = build_cocolofa_full_test(str(full_path), source_path=args.cocolofa_source)
        print(f"Saved {len(full_items)} CoCoLoFa full test instances to {full_path}")
    if args.cocolofa_dev:
        dev_path = project_root / "data" / "cocolofa_dev.json"
        dev_items = build_cocolofa_dev(str(dev_path), source_path=args.cocolofa_dev_source)
        print(f"Saved {len(dev_items)} CoCoLoFa full dev instances to {dev_path}")
    if args.cocolofa_dev_sample:
        dev_sample_path = project_root / "data" / "cocolofa_dev_sample.json"
        dev_sample_items = build_cocolofa_dev_sample(
            str(dev_sample_path), source_path=args.cocolofa_dev_source
        )
        print(f"Saved {len(dev_sample_items)} CoCoLoFa stratified dev sample instances to {dev_sample_path}")
    if args.cocolofa_train:
        train_path = project_root / "data" / "cocolofa_train.json"
        train_items = build_cocolofa_train(str(train_path), source_path=args.cocolofa_train_source)
        print(f"Saved {len(train_items)} CoCoLoFa train instances to {train_path}")
    if args.scheme_foils:
        sf_path = project_root / "data" / "scheme_foils_cocolofa.json"
        sf_items = build_scheme_foils_cocolofa(str(sf_path), source_path=args.scheme_foils_source)
        print(f"Saved {len(sf_items)} Scheme Foils CoCoLoFa matched valid instances to {sf_path}")
