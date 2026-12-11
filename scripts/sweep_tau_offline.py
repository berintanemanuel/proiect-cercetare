"""Offline sweep of the DeBERTa confidence gate (tau / valid_skip_threshold) for Hybrid_VBC.

Simulates applying `--valid-skip-threshold tau` on saved `predictions.json` without
making any new LLM calls. When `P(Valid) >= tau`, Step 2 verification is skipped and
the item is predicted as `Valid` (0 LLM calls); otherwise the saved `Hybrid_VBC`
prediction is used (1 LLM call).

Sources for `P(Valid)`:
  1. Exact probabilities from `--routing <deberta_step1_*_routing.json>` if provided.
  2. Otherwise parsed from `Pure_DeBERTa`'s `explanation` field (`P(Valid)=...`) in
     `predictions.json` (2-decimal precision).
"""

import argparse
import json
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_experiments import DATASET_SPECS, load_dataset_items
from src.evaluate import evaluate_predictions

P_VALID_RE = re.compile(r"P\(Valid\)=([0-9]*\.?[0-9]+)")
DEFAULT_TAUS: tuple[float, ...] = (
    0.50,
    0.60,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.92,
    0.95,
    0.97,
    0.99,
)


def extract_valid_probs(
    pure_deberta_preds: list[dict] | None,
    routing_preds: dict[str, dict] | None = None,
) -> dict[str, float]:
    """Return mapping of instance_id -> P(Valid)."""
    probs: dict[str, float] = {}
    if routing_preds is not None:
        for item_id, rec in routing_preds.items():
            probs[item_id] = float(rec.get("encoder_valid_prob", 0.0))
        return probs

    if not pure_deberta_preds:
        raise ValueError(
            "Neither --routing nor Pure_DeBERTa predictions in predictions.json were found."
        )

    for pred in pure_deberta_preds:
        explanation = str(pred.get("explanation", ""))
        match = P_VALID_RE.search(explanation)
        if not match:
            raise ValueError(
                f"Could not parse P(Valid) from Pure_DeBERTa explanation for "
                f"{pred.get('instance_id')!r}: {explanation!r}"
            )
        probs[pred["instance_id"]] = float(match.group(1))
    return probs


def apply_tau_gate(
    hybrid_preds: list[dict],
    valid_probs: dict[str, float],
    tau: float | None,
) -> tuple[list[dict], int]:
    """Apply confidence gate `tau` to saved Hybrid_VBC predictions.

    Returns `(gated_predictions, skipped_count)`.
    """
    if tau is None:
        return hybrid_preds, 0

    gated: list[dict] = []
    skipped = 0
    for pred in hybrid_preds:
        item_id = pred["instance_id"]
        if item_id not in valid_probs:
            raise KeyError(f"Missing P(Valid) for instance_id={item_id!r}")
        p_valid = valid_probs[item_id]
        if p_valid >= tau:
            skipped += 1
            gated.append(
                {
                    **pred,
                    "predicted_fine_label": "Valid",
                    "predicted_label": "Valid",
                    "detected_scheme": "none",
                    "primary_scheme": "none",
                    "secondary_scheme": "none",
                    "verifications": [],
                    "violated_question_id": None,
                    "warrant_fallback_triggered": False,
                    "explanation": (
                        f"Offline tau gate skipped Step 2 "
                        f"(P(Valid)={p_valid:.3f} >= {tau:.3f})."
                    ),
                }
            )
        else:
            gated.append(pred)
    return gated, skipped


def format_tau_label(tau: float | None) -> str:
    return "None (base)" if tau is None else f"{tau:.2f}"


def sweep_dataset(
    dataset_name: str,
    items: list[dict],
    ds_preds: dict[str, list[dict]],
    taus: list[float | None],
    routing_preds: dict[str, dict] | None = None,
) -> dict:
    """Run the offline tau sweep for a single dataset."""
    spec = DATASET_SPECS[dataset_name]
    hybrid_preds = ds_preds["Hybrid_VBC"]
    valid_probs = extract_valid_probs(ds_preds.get("Pure_DeBERTa"), routing_preds)

    rows: list[dict] = []
    for tau in taus:
        gated_preds, skipped = apply_tau_gate(hybrid_preds, valid_probs, tau)
        metrics = evaluate_predictions(items, gated_preds, target_classes=spec["classes"])
        n = len(gated_preds)
        rows.append(
            {
                "tau": tau,
                "skipped": skipped,
                "skip_rate": round(skipped / n, 4) if n else 0.0,
                "calls_per_item": round((n - skipped) / n, 4) if n else 0.0,
                "macro_f1": metrics["macro_f1"],
                "accuracy": metrics["accuracy"],
                "overall_accuracy": metrics["overall_accuracy"],
                "fpr_all_valid": metrics["fpr_all_valid"],
                "fpr_bare": metrics["fpr_bare"],
                "fpr_supporting": metrics["fpr_supporting"],
                "css": metrics["css"],
            }
        )

    references: dict[str, dict] = {}
    for ref_model in ("CoT", "VBC", "Pure_DeBERTa"):
        if ref_model in ds_preds:
            m = evaluate_predictions(items, ds_preds[ref_model], target_classes=spec["classes"])
            references[ref_model] = {
                "macro_f1": m["macro_f1"],
                "overall_accuracy": m["overall_accuracy"],
                "fpr_all_valid": m["fpr_all_valid"],
                "fpr_bare": m["fpr_bare"],
                "fpr_supporting": m["fpr_supporting"],
                "css": m["css"],
            }

    return {"dataset": dataset_name, "num_items": len(items), "sweep": rows, "references": references}


def print_dataset_table(result: dict) -> None:
    ds = result["dataset"]
    n = result["num_items"]
    print(f"\n=== {ds} (N={n}) ===")
    if ds.startswith("triplets"):
        header = (
            f"{'tau':<12} | {'Macro-F1':>8} | {'FPR_val':>8} | {'FPR_sup':>8} | "
            f"{'CSS':>7} | {'Acc':>7} | {'Skip%':>7} | {'Calls/it':>8}"
        )
        print(header)
        print("-" * len(header))
        for r in result["sweep"]:
            print(
                f"{format_tau_label(r['tau']):<12} | {r['macro_f1']:>8.4f} | "
                f"{r['fpr_all_valid']:>8.4f} | {r['fpr_supporting']:>8.4f} | "
                f"{r['css']:>7.4f} | {r['overall_accuracy']:>7.4f} | "
                f"{r['skip_rate']*100:>6.1f}% | {r['calls_per_item']:>8.3f}"
            )
        print("-" * len(header))
        for name, ref in result["references"].items():
            print(
                f"{name:<12} | {ref['macro_f1']:>8.4f} | {ref['fpr_all_valid']:>8.4f} | "
                f"{ref['fpr_supporting']:>8.4f} | {ref['css']:>7.4f} | "
                f"{ref['overall_accuracy']:>7.4f} | {'-':>7} | {'-':>8}"
            )
    elif ds == "scheme_foils":
        header = f"{'tau':<12} | {'Foil_FPR':>8} | {'Acc':>7} | {'Skip%':>7} | {'Calls/it':>8}"
        print(header)
        print("-" * len(header))
        for r in result["sweep"]:
            print(
                f"{format_tau_label(r['tau']):<12} | {r['fpr_all_valid']:>8.4f} | "
                f"{r['overall_accuracy']:>7.4f} | {r['skip_rate']*100:>6.1f}% | "
                f"{r['calls_per_item']:>8.3f}"
            )
        print("-" * len(header))
        for name, ref in result["references"].items():
            print(
                f"{name:<12} | {ref['fpr_all_valid']:>8.4f} | "
                f"{ref['overall_accuracy']:>7.4f} | {'-':>7} | {'-':>8}"
            )
    else:
        header = (
            f"{'tau':<12} | {'Macro-F1':>8} | {'ValidFPR':>8} | {'Acc':>7} | "
            f"{'Skip%':>7} | {'Calls/it':>8}"
        )
        print(header)
        print("-" * len(header))
        for r in result["sweep"]:
            print(
                f"{format_tau_label(r['tau']):<12} | {r['macro_f1']:>8.4f} | "
                f"{r['fpr_all_valid']:>8.4f} | {r['overall_accuracy']:>7.4f} | "
                f"{r['skip_rate']*100:>6.1f}% | {r['calls_per_item']:>8.3f}"
            )
        print("-" * len(header))
        for name, ref in result["references"].items():
            print(
                f"{name:<12} | {ref['macro_f1']:>8.4f} | {ref['fpr_all_valid']:>8.4f} | "
                f"{ref['overall_accuracy']:>7.4f} | {'-':>7} | {'-':>8}"
            )


def verify_baseline_against_metrics(
    results: dict[str, dict],
    metrics_path: Path,
) -> None:
    """Assert that tau=None matches Hybrid_VBC in experiment_metrics.json."""
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    for ds_name, res in results.items():
        if ds_name not in saved or "Hybrid_VBC" not in saved[ds_name]:
            continue
        expected = saved[ds_name]["Hybrid_VBC"]
        base_row = res["sweep"][0]
        for key in ("macro_f1", "fpr_all_valid", "overall_accuracy", "css"):
            if abs(base_row[key] - expected[key]) > 1e-4:
                raise AssertionError(
                    f"Mismatch on {ds_name}.{key}: offline={base_row[key]} vs saved={expected[key]}"
                )
    print(f"\n[OK] Verified tau=None reproduces {metrics_path.name} Hybrid_VBC metrics exactly.")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline sweep of Hybrid_VBC valid_skip_threshold (tau) on saved predictions."
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Path to predictions.json containing Hybrid_VBC (and Pure_DeBERTa) predictions.",
    )
    parser.add_argument(
        "--routing",
        type=Path,
        default=None,
        help="Optional path to deberta_step1_*_routing.json for exact P(Valid) probabilities.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="Directory containing dataset JSON files (default: <repo>/data).",
    )
    parser.add_argument(
        "--taus",
        type=str,
        default=",".join(f"{t:.2f}" for t in DEFAULT_TAUS),
        help="Comma-separated tau thresholds to evaluate (default: 0.50..0.99).",
    )
    parser.add_argument(
        "--verify-metrics",
        type=Path,
        default=None,
        help="Optional path to experiment_metrics.json to verify tau=None matches baseline.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON path to save full sweep results.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    predictions_by_ds: dict[str, dict[str, list[dict]]] = json.loads(
        args.predictions.read_text(encoding="utf-8")
    )

    routing_preds: dict[str, dict] | None = None
    if args.routing is not None:
        raw_routing = json.loads(args.routing.read_text(encoding="utf-8"))
        routing_preds = raw_routing["predictions"]
        print(f"Loaded exact P(Valid) probabilities from {args.routing}")
    else:
        print("Using P(Valid) parsed from Pure_DeBERTa explanations in predictions.json (2-decimal precision).")

    taus: list[float | None] = [None] + [float(x.strip()) for x in args.taus.split(",") if x.strip()]

    all_results: dict[str, dict] = {}
    for ds_name, ds_preds in predictions_by_ds.items():
        if ds_name not in DATASET_SPECS:
            print(f"[Skip] Unknown dataset {ds_name!r} (not in DATASET_SPECS).")
            continue
        if "Hybrid_VBC" not in ds_preds:
            print(f"[Skip] {ds_name!r} has no Hybrid_VBC predictions.")
            continue
        items = load_dataset_items(DATASET_SPECS[ds_name], args.data_dir)
        res = sweep_dataset(ds_name, items, ds_preds, taus, routing_preds=routing_preds)
        all_results[ds_name] = res
        print_dataset_table(res)

    if args.verify_metrics is not None:
        verify_baseline_against_metrics(all_results, args.verify_metrics)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        print(f"\nSaved sweep results to {args.output}")


if __name__ == "__main__":
    main()
