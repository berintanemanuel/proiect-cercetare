"""Run the 4 fallacy detection models on Context Triplets and CoCoLoFa and save metrics."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.classifiers import (
    classify_cot,
    classify_hybrid_vbc,
    classify_vbc,
    classify_vbc_ablated,
    classify_zero_shot,
)
from src.evaluate import evaluate_predictions
from src.llm_client import LLMClient
from src.step1_router import PrecomputedStep1Router
from src.taxonomy import COCOLOFA_FALLACY_CLASSES, FALLACY_CLASSES

ALL_MODEL_NAMES: tuple[str, ...] = (
    "ZeroShot",
    "CoT",
    "VBC_Ablated",
    "VBC",
    "Pure_DeBERTa",
    "Hybrid_VBC",
)


def load_dataset_items(
    spec: dict,
    data_dir: Path,
    limit: int | None = None,
) -> list[dict]:
    """Load dataset items from disk and apply optional fallacy-class filtering and limit."""
    ds_path = data_dir / spec["filename"]
    items: list[dict] = json.loads(ds_path.read_text(encoding="utf-8"))
    filter_classes = spec.get("filter_fallacy_classes")
    if filter_classes is not None:
        allowed = set(filter_classes)
        items = [it for it in items if it.get("fallacy_type") in allowed]
    if limit:
        items = items[:limit]
    return items


def run_models_on_dataset(
    items: list[dict],
    llm: LLMClient,
    candidate_classes: tuple[str, ...],
    dataset_name: str,
    allow_abstention: bool | None = None,
    workers: int = 1,
    step1_router: PrecomputedStep1Router | None = None,
    selected_models: tuple[str, ...] | list[str] | None = None,
) -> tuple[dict[str, dict], dict[str, list[dict]]]:
    """Run selected fallacy classifiers on a list of items (optionally concurrently)."""
    def _vbc_fn(it: dict) -> dict:
        eff_abstention = it.get("allow_abstention") if allow_abstention is None else allow_abstention
        return classify_vbc(it, llm, candidate_classes, allow_abstention=eff_abstention)

    models: dict[str, object] = {
        "ZeroShot": lambda it: classify_zero_shot(it, llm, candidate_classes),
        "CoT": lambda it: classify_cot(it, llm, candidate_classes),
        "VBC_Ablated": lambda it: classify_vbc_ablated(it, llm, candidate_classes),
        "VBC": _vbc_fn,
    }
    if step1_router is not None:
        def _hybrid_vbc_fn(it: dict) -> dict:
            eff_abstention = it.get("allow_abstention") if allow_abstention is None else allow_abstention
            return classify_hybrid_vbc(
                it,
                llm,
                step1_router,
                candidate_classes=candidate_classes,
                allow_abstention=eff_abstention,
            )

        models["Pure_DeBERTa"] = lambda it: step1_router.predict_pure_encoder(it)
        models["Hybrid_VBC"] = _hybrid_vbc_fn

    if selected_models is not None:
        requested = [m.strip() for m in selected_models if m.strip()]
        unknown = [m for m in requested if m not in ALL_MODEL_NAMES]
        if unknown:
            raise ValueError(f"Unknown model(s) requested: {unknown}. Choose from {ALL_MODEL_NAMES}.")
        missing_router = [m for m in requested if m in ("Pure_DeBERTa", "Hybrid_VBC") and step1_router is None]
        if missing_router:
            raise ValueError(
                f"Model(s) {missing_router} require --step1-predictions (step1_router must be provided)."
            )
        models = {m: models[m] for m in requested}

    metrics_by_model: dict[str, dict] = {}
    preds_by_model: dict[str, list[dict]] = {}
    n_workers = max(1, int(workers))

    for model_name, classify_fn in models.items():
        print(f"[{dataset_name}] Running {model_name} on {len(items)} items (workers={n_workers})...")
        llm.reset_usage_stats()
        t0 = time.perf_counter()
        if n_workers == 1:
            preds: list[dict] = []
            for idx, item in enumerate(items, start=1):
                preds.append(classify_fn(item))
                if idx % 20 == 0 or idx == len(items):
                    print(f"  {model_name}: {idx}/{len(items)} completed")
        else:
            ordered: list[dict | None] = [None] * len(items)
            done = 0
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                future_to_idx = {
                    pool.submit(classify_fn, item): idx for idx, item in enumerate(items)
                }
                for fut in as_completed(future_to_idx):
                    idx = future_to_idx[fut]
                    ordered[idx] = fut.result()
                    done += 1
                    if done % 20 == 0 or done == len(items):
                        print(f"  {model_name}: {done}/{len(items)} completed")
            preds = [p for p in ordered if p is not None]

        wall_time_s = round(time.perf_counter() - t0, 3)
        stats = llm.get_usage_stats(num_items=len(items))
        stats["wall_time_s"] = wall_time_s

        preds_by_model[model_name] = preds
        metrics = evaluate_predictions(items, preds, target_classes=candidate_classes)
        metrics["inference_stats"] = stats
        metrics["warrant_fallback_count"] = sum(
            1 for p in preds if p.get("warrant_fallback_triggered")
        )
        metrics_by_model[model_name] = metrics

    return metrics_by_model, preds_by_model


def print_summary_table(
    title: str,
    metrics_by_model: dict[str, dict],
    is_triplets: bool,
    is_negatives_only: bool = False,
) -> None:
    """Print a clean Markdown table of results and inference cost stats to the terminal."""
    print(f"\n### {title}")
    if is_triplets:
        print("| Model | FPR (Bare) | FPR (Supporting) | FPR (All Valid) | CSS | Undermining Macro-F1 | Overall Acc |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for name, m in metrics_by_model.items():
            print(
                f"| {name} | {m['fpr_bare']:.1%} | {m['fpr_supporting']:.1%} | "
                f"{m['fpr_all_valid']:.1%} | {m['css']:.1%} | "
                f"{m['macro_f1']:.1%} | {m['overall_accuracy']:.1%} |"
            )
    elif is_negatives_only:
        print("| Model | FPR (Matched Valid) | Valid Accuracy |")
        print("|---|---:|---:|")
        for name, m in metrics_by_model.items():
            print(f"| {name} | {m['fpr_all_valid']:.1%} | {m['overall_accuracy']:.1%} |")
    else:
        print("| Model | FPR (Valid Comments) | 8-Class Macro-F1 | Overall Accuracy |")
        print("|---|---:|---:|---:|")
        for name, m in metrics_by_model.items():
            print(
                f"| {name} | {m['fpr_all_valid']:.1%} | "
                f"{m['macro_f1']:.1%} | {m['overall_accuracy']:.1%} |"
            )

    if any("inference_stats" in m for m in metrics_by_model.values()):
        print("\n| Model | Calls/Item | Live / Cache | Avg Prompt Tok | Avg Compl Tok | Avg Latency (ms) | Wall (s) |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for name, m in metrics_by_model.items():
            st = m.get("inference_stats", {})
            calls_per_item = st.get("calls_per_item", 0.0)
            live = st.get("live_calls", 0)
            cache = st.get("cache_hits", 0)
            avg_p = st.get("mean_prompt_tokens")
            avg_c = st.get("mean_completion_tokens")
            avg_lat = st.get("mean_latency_ms")
            wall_s = st.get("wall_time_s", 0.0)
            print(
                f"| {name} | {calls_per_item:.2f} | {live}/{cache} | "
                f"{avg_p if avg_p is not None else 'n/a'} | "
                f"{avg_c if avg_c is not None else 'n/a'} | "
                f"{avg_lat if avg_lat is not None else 'n/a'} | {wall_s:.2f} |"
            )


def backup_existing_results(
    results_dir: Path,
    backup_root: Path,
    current_model: str,
) -> Path | None:
    """Back up existing metrics/predictions files if they were produced by a different model."""
    metrics_file = results_dir / "experiment_metrics.json"
    preds_file = results_dir / "predictions.json"
    if not metrics_file.exists() and not preds_file.exists():
        return None

    existing_model: str | None = None
    if metrics_file.exists():
        try:
            data = json.loads(metrics_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("model"), str):
                existing_model = data["model"]
        except (OSError, json.JSONDecodeError):
            existing_model = None

    if existing_model == current_model:
        return None

    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", existing_model or "unknown").strip("_") or "unknown"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = backup_root / f"{timestamp}_{safe_model}"
    suffix = 1
    while backup_dir.exists():
        backup_dir = backup_root / f"{timestamp}_{safe_model}_{suffix}"
        suffix += 1
    backup_dir.mkdir(parents=True, exist_ok=True)

    for src_file in (metrics_file, preds_file):
        if src_file.exists():
            shutil.copy2(src_file, backup_dir / src_file.name)

    print(f"[Backup] Existing results for '{existing_model or 'unknown'}' saved to {backup_dir}")
    return backup_dir


DATASET_SPECS: dict[str, dict] = {
    "triplets": {
        "filename": "context_triplets.json",
        "classes": FALLACY_CLASSES,
        "display_name": "Context Triplets",
        "is_triplets": True,
        "is_negatives_only": False,
        "allow_abstention": None,
    },
    "triplets_cocolofa8": {
        "filename": "context_triplets.json",
        "classes": COCOLOFA_FALLACY_CLASSES,
        "display_name": "Context Triplets (CoCoLoFa 8-Class)",
        "is_triplets": True,
        "is_negatives_only": False,
        "allow_abstention": None,
        "filter_fallacy_classes": COCOLOFA_FALLACY_CLASSES,
    },
    "cocolofa": {
        "filename": "cocolofa_sample.json",
        "classes": COCOLOFA_FALLACY_CLASSES,
        "display_name": "CoCoLoFa Sample",
        "is_triplets": False,
        "is_negatives_only": False,
        "allow_abstention": None,
    },
    "cocolofa_full": {
        "filename": "cocolofa_full_test.json",
        "classes": COCOLOFA_FALLACY_CLASSES,
        "display_name": "CoCoLoFa Full Test",
        "is_triplets": False,
        "is_negatives_only": False,
        "allow_abstention": None,
    },
    "cocolofa_dev": {
        "filename": "cocolofa_dev.json",
        "classes": COCOLOFA_FALLACY_CLASSES,
        "display_name": "CoCoLoFa Full Dev",
        "is_triplets": False,
        "is_negatives_only": False,
        "allow_abstention": None,
    },
    "cocolofa_dev_sample": {
        "filename": "cocolofa_dev_sample.json",
        "classes": COCOLOFA_FALLACY_CLASSES,
        "display_name": "CoCoLoFa Dev Sample",
        "is_triplets": False,
        "is_negatives_only": False,
        "allow_abstention": None,
    },
    "scheme_foils": {
        "filename": "scheme_foils_cocolofa.json",
        "classes": COCOLOFA_FALLACY_CLASSES,
        "display_name": "Scheme Foils (CoCoLoFa Matched Valid)",
        "is_triplets": False,
        "is_negatives_only": True,
        "allow_abstention": False,
    },
}


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for running fallacy detection experiments."""
    parser = argparse.ArgumentParser(description="Run VBC fallacy detection experiments.")
    parser.add_argument("--model", type=str, default=None, help="LLM model name (overrides .env)")
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Optional OpenAI-compatible base URL (e.g. http://127.0.0.1:1234/v1)",
    )
    parser.add_argument(
        "--dataset",
        choices=[
            "all",
            "eval_suite",
            "dev_suite",
            "hybrid_dev_suite",
            "triplets",
            "triplets_cocolofa8",
            "cocolofa",
            "cocolofa_full",
            "cocolofa_dev",
            "cocolofa_dev_sample",
            "scheme_foils",
        ],
        default="all",
        help=(
            "Dataset selection ('dev_suite' runs triplets + cocolofa_dev_sample + scheme_foils; "
            "'hybrid_dev_suite' runs triplets_cocolofa8 + cocolofa_dev_sample + scheme_foils; "
            "'eval_suite' runs triplets + cocolofa_full + scheme_foils; 'all' runs triplets + cocolofa sample)"
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of items to run (for quick smoke testing)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent request workers (use 8-16 for local vLLM batching; keep 1 for rate-limited APIs)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Optional max_tokens cap passed to OpenAI-compatible endpoints (e.g. 1024 on vLLM)",
    )
    parser.add_argument(
        "--strict-model",
        action="store_true",
        help="Disable cross-model Gemini cache sharing and automatic fallback rotation",
    )
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Send chat_template_kwargs={'enable_thinking': False} (for Qwen3 / Qwen3.5 non-thinking inference)",
    )
    parser.add_argument(
        "--step1-predictions",
        type=str,
        default=None,
        help="Optional path to precomputed encoder Step 1 routing JSON (enables Pure_DeBERTa and Hybrid_VBC)",
    )
    parser.add_argument(
        "--valid-skip-threshold",
        type=float,
        default=None,
        help="Optional encoder P(Valid) threshold to skip LLM Step 2 in Hybrid_VBC (default: None = always verify)",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help=(
            "Optional comma-separated subset of models to run "
            "(e.g. 'Pure_DeBERTa,Hybrid_VBC' or 'ZeroShot,CoT,VBC_Ablated,VBC')"
        ),
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    step1_router = (
        PrecomputedStep1Router(
            args.step1_predictions,
            valid_skip_threshold=args.valid_skip_threshold,
        )
        if args.step1_predictions
        else None
    )
    selected_models = (
        [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    )

    llm = LLMClient(
        model=args.model,
        base_url=args.base_url,
        cache_path=str(PROJECT_ROOT / "cache" / "llm_cache.db"),
        strict_model=args.strict_model,
        max_tokens=args.max_tokens,
        disable_thinking=args.disable_thinking,
    )
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    backup_existing_results(results_dir, PROJECT_ROOT / "results_backup", llm.model)

    metrics_file = results_dir / "experiment_metrics.json"
    preds_file = results_dir / "predictions.json"

    run_config = llm.decoding_metadata()
    if step1_router is not None:
        run_config["step1_predictions_path"] = str(step1_router.predictions_path)
        run_config["step1_predictions_meta"] = step1_router.metadata
        run_config["valid_skip_threshold"] = step1_router.valid_skip_threshold

    all_metrics: dict[str, dict] = {
        "model": llm.model,
        "run_config": run_config,
    }
    all_predictions: dict[str, dict] = {}
    merge_existing = (
        (args.dataset not in ("all", "eval_suite", "dev_suite", "hybrid_dev_suite") or selected_models is not None)
        and not args.limit
    )
    if merge_existing:
        if metrics_file.exists():
            try:
                existing_m = json.loads(metrics_file.read_text(encoding="utf-8"))
                if isinstance(existing_m, dict):
                    all_metrics.update(existing_m)
                    all_metrics["model"] = llm.model
                    all_metrics["run_config"] = run_config
            except (OSError, json.JSONDecodeError):
                pass
        if preds_file.exists():
            try:
                existing_p = json.loads(preds_file.read_text(encoding="utf-8"))
                if isinstance(existing_p, dict):
                    all_predictions.update(existing_p)
            except (OSError, json.JSONDecodeError):
                pass

    if args.dataset == "all":
        selected_keys = ["triplets", "cocolofa"]
    elif args.dataset == "eval_suite":
        selected_keys = ["triplets", "cocolofa_full", "scheme_foils"]
    elif args.dataset == "dev_suite":
        selected_keys = ["triplets", "cocolofa_dev_sample", "scheme_foils"]
    elif args.dataset == "hybrid_dev_suite":
        selected_keys = ["triplets_cocolofa8", "cocolofa_dev_sample", "scheme_foils"]
    else:
        selected_keys = [args.dataset]

    for ds_key in selected_keys:
        spec = DATASET_SPECS[ds_key]
        ds_items = load_dataset_items(spec, PROJECT_ROOT / "data", limit=args.limit)
        ds_metrics, ds_preds = run_models_on_dataset(
            ds_items,
            llm,
            spec["classes"],
            spec["display_name"],
            allow_abstention=spec.get("allow_abstention"),
            workers=args.workers,
            step1_router=step1_router,
            selected_models=selected_models,
        )
        if selected_models is not None and isinstance(all_metrics.get(ds_key), dict):
            all_metrics[ds_key].update(ds_metrics)
        else:
            all_metrics[ds_key] = ds_metrics
        if selected_models is not None and isinstance(all_predictions.get(ds_key), dict):
            all_predictions[ds_key].update(ds_preds)
        else:
            all_predictions[ds_key] = ds_preds
        print_summary_table(
            f"{spec['display_name']} Results",
            ds_metrics,
            is_triplets=spec["is_triplets"],
            is_negatives_only=spec.get("is_negatives_only", False),
        )
        metrics_file.write_text(json.dumps(all_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        preds_file.write_text(json.dumps(all_predictions, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nSaved metrics to {metrics_file}")
    print(f"Saved detailed predictions to {preds_file}")


if __name__ == "__main__":
    main()
