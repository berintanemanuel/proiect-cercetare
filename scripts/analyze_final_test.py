"""Generate paper-ready tables, 95% bootstrap CIs, exact McNemar tests, and qualitative
walkthroughs from a completed final test run (`experiment_metrics.json` + `predictions.json`).

Usage:
    python scripts/analyze_final_test.py --results-dir <path_to_final_test_dir>
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_experiments import DATASET_SPECS, load_dataset_items
from src.evaluate import evaluate_predictions
from src.taxonomy import COCOLOFA_FALLACY_CLASSES, FALLACY_TO_SCHEME, is_fallacy_label, to_coarse_label


def exact_mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar test p-value from discordant pair counts (b, c).

    b = count where Model A is correct (or non-FP) and Model B is wrong (or FP)
    c = count where Model A is wrong (or FP) and Model B is correct (or non-FP)
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Two-sided exact binomial p-value with p=0.5
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def format_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def bootstrap_ci_binary(outcomes: list[int], n_boot: int = 5000, seed: int = 42) -> tuple[float, float, float]:
    """Return (point_est, ci_low, ci_high) for mean of 0/1 outcomes via percentile bootstrap."""
    n = len(outcomes)
    if n == 0:
        return 0.0, 0.0, 0.0
    point = sum(outcomes) / n
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        s = sum(outcomes[rng.randrange(n)] for _ in range(n))
        means.append(s / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return point, lo, hi


def bootstrap_ci_macro_f1(
    y_true: list[str],
    y_pred: list[str],
    classes: tuple[str, ...],
    n_boot: int = 5000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (point_est, ci_low, ci_high) for multi-class Macro-F1 via percentile bootstrap."""
    n = len(y_true)
    if n == 0:
        return 0.0, 0.0, 0.0

    def _f1(indices: list[int]) -> float:
        tp = Counter()
        fp = Counter()
        fn = Counter()
        seen = set()
        for idx in indices:
            t = y_true[idx]
            p = y_pred[idx]
            seen.add(t)
            seen.add(p)
            if t == p:
                tp[t] += 1
            else:
                fp[p] += 1
                fn[t] += 1
        active = [c for c in classes if c in seen] or list(classes)
        f1s = []
        for c in active:
            denom = 2 * tp[c] + fp[c] + fn[c]
            f1s.append((2 * tp[c] / denom) if denom > 0 else 0.0)
        return sum(f1s) / len(active)

    point = _f1(list(range(n)))
    rng = random.Random(seed)
    vals = [_f1([rng.randrange(n) for _ in range(n)]) for _ in range(n_boot)]
    vals.sort()
    return point, vals[int(0.025 * n_boot)], vals[int(0.975 * n_boot)]


def fmt_ci(pt: float, lo: float, hi: float) -> str:
    return f"{pt*100:.1f}% [{lo*100:.1f}, {hi*100:.1f}]"


def group_triplets(items: list[dict]) -> dict[str, dict[str, dict]]:
    by_t: dict[str, dict[str, dict]] = {}
    for it in items:
        by_t.setdefault(it["triplet_id"], {})[it["condition"]] = it
    return by_t


def compute_triplet_table(
    items: list[dict],
    preds_by_model: dict[str, list[dict]],
    models: list[str],
    n_boot: int,
    seed: int,
) -> tuple[str, dict]:
    by_t = group_triplets(items)
    t_ids = sorted(by_t.keys())
    n_t = len(t_ids)
    lines = [
        "| Model | Bare FPR | Bare NEC | Supp FPR | All-Valid FPR (95% CI) | CSS (95% CI) | C_triplet | C_coarse | Und F1 | Overall Acc (95% CI) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    stats_out: dict[str, dict] = {}
    for m in models:
        m_preds = preds_by_model.get(m, [])
        p_by_id = {p["instance_id"]: p for p in m_preds}
        ev = evaluate_predictions(items, m_preds, target_classes=COCOLOFA_FALLACY_CLASSES)

        valid_fp_flags = [
            1 if is_fallacy_label(p_by_id[it["id"]]["predicted_label"]) else 0
            for it in items
            if to_coarse_label(it["true_label"]) == "Valid" and it["id"] in p_by_id
        ]
        acc_flags = [
            1 if to_coarse_label(p_by_id[it["id"]]["predicted_label"]) == to_coarse_label(it["true_label"]) else 0
            for it in items
            if it["id"] in p_by_id
        ]
        css_flags = [
            1
            if (
                not is_fallacy_label(p_by_id[by_t[tid]["supporting"]["id"]]["predicted_label"])
                and p_by_id[by_t[tid]["undermining"]["id"]]["predicted_label"] == by_t[tid]["undermining"]["true_label"]
            )
            else 0
            for tid in t_ids
        ]
        bare_nec = sum(
            1 for tid in t_ids if p_by_id[by_t[tid]["bare"]["id"]].get("predicted_fine_label") == "Not Enough Context"
        )
        c_strict = sum(
            1
            for tid in t_ids
            if p_by_id[by_t[tid]["bare"]["id"]].get("predicted_fine_label") == "Not Enough Context"
            and p_by_id[by_t[tid]["supporting"]["id"]].get("predicted_fine_label") == "Valid"
            and p_by_id[by_t[tid]["undermining"]["id"]]["predicted_label"] == by_t[tid]["undermining"]["true_label"]
        )
        c_coarse = sum(
            1
            for tid in t_ids
            if not is_fallacy_label(p_by_id[by_t[tid]["bare"]["id"]]["predicted_label"])
            and not is_fallacy_label(p_by_id[by_t[tid]["supporting"]["id"]]["predicted_label"])
            and p_by_id[by_t[tid]["undermining"]["id"]]["predicted_label"] == by_t[tid]["undermining"]["true_label"]
        )

        fpr_ci = bootstrap_ci_binary(valid_fp_flags, n_boot=n_boot, seed=seed)
        css_ci = bootstrap_ci_binary(css_flags, n_boot=n_boot, seed=seed)
        acc_ci = bootstrap_ci_binary(acc_flags, n_boot=n_boot, seed=seed)

        lines.append(
            f"| {m} | {ev['fpr_bare']*100:.1f}% | {bare_nec/n_t*100:.1f}% | {ev['fpr_supporting']*100:.1f}% | "
            f"{fmt_ci(*fpr_ci)} | {fmt_ci(*css_ci)} | {c_strict/n_t*100:.1f}% | {c_coarse/n_t*100:.1f}% | "
            f"{ev['macro_f1']*100:.1f}% | {fmt_ci(*acc_ci)} |"
        )
        stats_out[m] = {
            "fpr_bare": ev["fpr_bare"],
            "bare_nec": round(bare_nec / n_t, 4),
            "fpr_supporting": ev["fpr_supporting"],
            "fpr_all_valid_ci": [round(x, 4) for x in fpr_ci],
            "css_ci": [round(x, 4) for x in css_ci],
            "c_triplet": round(c_strict / n_t, 4),
            "c_coarse": round(c_coarse / n_t, 4),
            "undermining_macro_f1": ev["macro_f1"],
            "overall_acc_ci": [round(x, 4) for x in acc_ci],
        }
    return "\n".join(lines), stats_out


def compute_mcnemar_table(
    target_model: str,
    baselines: list[str],
    items: list[dict],
    preds_by_model: dict[str, list[dict]],
    mode: str,
) -> tuple[str, dict]:
    """Compare target_model vs each baseline via exact two-sided McNemar test.

    mode: 'accuracy' | 'valid_non_fp' | 'css'
    """
    p_target = {p["instance_id"]: p for p in preds_by_model[target_model]}
    lines = [
        f"| Comparison ({mode}) | {target_model} wins (b) | Baseline wins (c) | Exact McNemar p | Sig (p<0.05) |",
        "|---|---:|---:|---:|:---:|",
    ]
    out: dict[str, dict] = {}
    by_t = group_triplets(items) if mode == "css" else {}
    t_ids = sorted(by_t.keys()) if mode == "css" else []

    for base in baselines:
        if base not in preds_by_model or base == target_model:
            continue
        p_base = {p["instance_id"]: p for p in preds_by_model[base]}
        b = 0
        c = 0
        if mode == "accuracy":
            for it in items:
                iid = it["id"]
                t = to_coarse_label(it["true_label"])
                ok_a = to_coarse_label(p_target[iid]["predicted_label"]) == t
                ok_b = to_coarse_label(p_base[iid]["predicted_label"]) == t
                if ok_a and not ok_b:
                    b += 1
                elif ok_b and not ok_a:
                    c += 1
        elif mode == "valid_non_fp":
            for it in items:
                if to_coarse_label(it["true_label"]) != "Valid":
                    continue
                iid = it["id"]
                ok_a = not is_fallacy_label(p_target[iid]["predicted_label"])
                ok_b = not is_fallacy_label(p_base[iid]["predicted_label"])
                if ok_a and not ok_b:
                    b += 1
                elif ok_b and not ok_a:
                    c += 1
        elif mode == "css":
            for tid in t_ids:
                s_id = by_t[tid]["supporting"]["id"]
                u_id = by_t[tid]["undermining"]["id"]
                u_true = by_t[tid]["undermining"]["true_label"]
                ok_a = (not is_fallacy_label(p_target[s_id]["predicted_label"])) and (
                    p_target[u_id]["predicted_label"] == u_true
                )
                ok_b = (not is_fallacy_label(p_base[s_id]["predicted_label"])) and (
                    p_base[u_id]["predicted_label"] == u_true
                )
                if ok_a and not ok_b:
                    b += 1
                elif ok_b and not ok_a:
                    c += 1

        pval = exact_mcnemar_p(b, c)
        sig = "Yes" if pval < 0.05 else "No"
        lines.append(f"| {target_model} vs {base} | {b} | {c} | {format_p(pval)} | {sig} |")
        out[base] = {"b": b, "c": c, "p": pval}
    return "\n".join(lines), out


def find_walkthrough_examples(
    triplets_items: list[dict],
    cocolofa_items: list[dict],
    sf_items: list[dict],
    preds: dict[str, dict[str, list[dict]]],
) -> str:
    """Extract 4 concrete, paper-ready walkthrough examples from the final test predictions."""
    md: list[str] = ["## 6. Qualitative Walkthrough Examples (Ready for Paper Case Study / Error Analysis)\n"]

    # 1. Blind triplet where Hybrid_VBC achieves strict C_triplet while ZeroShot, CoT, Pure_DeBERTa fail
    if "triplets_cocolofa8" in preds:
        tp = preds["triplets_cocolofa8"]
        by_m = {m: {p["instance_id"]: p for p in rows} for m, rows in tp.items()}
        blind_t = group_triplets([it for it in triplets_items if it.get("split") == "blind_v2"])
        chosen_tid = None
        for tid, g in sorted(blind_t.items()):
            b_id, s_id, u_id = g["bare"]["id"], g["supporting"]["id"], g["undermining"]["id"]
            u_true = g["undermining"]["true_label"]
            hv_strict = (
                by_m["Hybrid_VBC"][b_id].get("predicted_fine_label") == "Not Enough Context"
                and by_m["Hybrid_VBC"][s_id].get("predicted_fine_label") == "Valid"
                and by_m["Hybrid_VBC"][u_id]["predicted_label"] == u_true
            )
            cot_fp = is_fallacy_label(by_m["CoT"][s_id]["predicted_label"])
            zs_fp = is_fallacy_label(by_m["ZeroShot"][s_id]["predicted_label"])
            deb_fp = is_fallacy_label(by_m["Pure_DeBERTa"][s_id]["predicted_label"])
            if hv_strict and cot_fp and zs_fp and deb_fp:
                chosen_tid = tid
                break
        if chosen_tid:
            g = blind_t[chosen_tid]
            b_id, s_id, u_id = g["bare"]["id"], g["supporting"]["id"], g["undermining"]["id"]
            md.append(f"### Example 1 — Blind Triplet Strict Counterfactual Flip (`{chosen_tid}`, `{g['undermining']['true_label']}`, domain: `{g['bare'].get('domain')}`)")
            md.append(f"- **Argument:** {g['bare']['argument']}")
            md.append(f"- **Supporting Context:** {g['supporting']['context']}")
            md.append(f"- **Undermining Context:** {g['undermining']['context']}")
            md.append("| Model | Bare | Supporting | Undermining |")
            md.append("|---|---|---|---|")
            for m in ("ZeroShot", "CoT", "VBC_Ablated", "Pure_DeBERTa", "VBC", "Hybrid_VBC"):
                if m in by_m:
                    md.append(
                        f"| {m} | {by_m[m][b_id].get('predicted_fine_label', by_m[m][b_id]['predicted_label'])} | "
                        f"{by_m[m][s_id].get('predicted_fine_label', by_m[m][s_id]['predicted_label'])} | "
                        f"{by_m[m][u_id].get('predicted_fine_label', by_m[m][u_id]['predicted_label'])} |"
                    )
            md.append(f"- **Hybrid_VBC Step 2 (Supporting):** {by_m['Hybrid_VBC'][s_id].get('explanation', '')}\n")

    # 2. CoCoLoFa Valid comment rescued by Hybrid_VBC Step 2 (NOT tau-skipped!) where ZeroShot/CoT/Pure_DeBERTa over-flagged
    if "cocolofa_full" in preds:
        cp = preds["cocolofa_full"]
        by_m = {m: {p["instance_id"]: p for p in rows} for m, rows in cp.items()}
        for it in cocolofa_items:
            if it["true_label"] != "Valid":
                continue
            iid = it["id"]
            hv = by_m["Hybrid_VBC"][iid]
            if (
                hv["predicted_label"] == "Valid"
                and "confidence gate" not in str(hv.get("explanation", "")).lower()
                and hv.get("detected_scheme") not in (None, "none")
                and is_fallacy_label(by_m["ZeroShot"][iid]["predicted_label"])
                and is_fallacy_label(by_m["CoT"][iid]["predicted_label"])
                and is_fallacy_label(by_m["Pure_DeBERTa"][iid]["predicted_label"])
            ):
                md.append(f"### Example 2 — CoCoLoFa Test Step 2 Rescue on Native Valid Comment (`{iid}`)")
                md.append(f"- **Comment:** {it['argument'][:350]}")
                md.append(
                    f"- **Predictions:** ZeroShot=`{by_m['ZeroShot'][iid]['predicted_label']}`, "
                    f"CoT=`{by_m['CoT'][iid]['predicted_label']}`, "
                    f"Pure_DeBERTa=`{by_m['Pure_DeBERTa'][iid]['predicted_label']}`, "
                    f"**Hybrid_VBC=`Valid`** (scheme checked: `{hv.get('detected_scheme')}`)"
                )
                md.append(f"- **Hybrid_VBC Explanation:** {hv.get('explanation', '')}\n")
                break

        # 3. CoCoLoFa Appeal to Authority error: DeBERTa Step 1 Top-1 correct, Qwen Step 2 -> none
        for it in cocolofa_items:
            if it["true_label"] != "Appeal to Authority":
                continue
            iid = it["id"]
            hv = by_m["Hybrid_VBC"][iid]
            if (
                hv.get("primary_scheme") == "authority_citation"
                and hv.get("detected_scheme") == "none"
                and hv["predicted_label"] == "Valid"
            ):
                md.append(f"### Example 3 — CoCoLoFa `Appeal to Authority` Step 2 Rejection Error (`{iid}`)")
                md.append(f"- **Comment:** {it['argument'][:350]}")
                md.append(
                    f"- **Hybrid_VBC trace:** Step 1 `primary_scheme=authority_citation` (correct), "
                    f"Step 2 set `instantiated_scheme='none'` -> predicted `Valid` (Pure_DeBERTa=`{by_m['Pure_DeBERTa'][iid]['predicted_label']}`)"
                )
                md.append(f"- **Hybrid_VBC Explanation:** {hv.get('explanation', '')}\n")
                break

    # 4. Scheme Foil: one rescued by Step 2 CQs, one over-flagged by Step 2
    if "scheme_foils" in preds:
        sp = preds["scheme_foils"]
        by_m = {m: {p["instance_id"]: p for p in rows} for m, rows in sp.items()}
        rescued = None
        overflagged = None
        for it in sf_items:
            iid = it["id"]
            hv = by_m["Hybrid_VBC"][iid]
            if (
                rescued is None
                and hv["predicted_label"] == "Valid"
                and hv.get("detected_scheme") not in (None, "none")
                and is_fallacy_label(by_m["Pure_DeBERTa"][iid]["predicted_label"])
            ):
                rescued = (it, hv)
            if (
                overflagged is None
                and is_fallacy_label(hv["predicted_label"])
                and by_m["CoT"][iid]["predicted_label"] == "Valid"
                and it.get("matched_fallacy_class") == "Slippery Slope"
            ):
                overflagged = (it, hv)
            if rescued and overflagged:
                break
        if rescued or overflagged:
            md.append("### Example 4 — Scheme Foils Contrast (Step 2 Rescue vs. Context-Free Strictness)")
            if rescued:
                it, hv = rescued
                md.append(
                    f"- **Rescued Foil (`{it['id']}`, matched `{it.get('matched_fallacy_class')}`):** "
                    f"{it['argument'][:300]}"
                )
                md.append(
                    f"  - Pure_DeBERTa=`{by_m['Pure_DeBERTa'][it['id']]['predicted_label']}` (FP), "
                    f"**Hybrid_VBC=`Valid`** via CQs Satisfied (`{hv.get('detected_scheme')}`): {hv.get('explanation', '')}"
                )
            if overflagged:
                it, hv = overflagged
                md.append(
                    f"- **Over-Flagged Foil (`{it['id']}`, matched `{it.get('matched_fallacy_class')}`):** "
                    f"{it['argument'][:300]}"
                )
                md.append(
                    f"  - CoT=`Valid`, Hybrid_VBC=`{hv['predicted_label']}` (FP under `context=''`, `allow_abstention=False`): "
                    f"{hv.get('explanation', '')}\n"
                )

    return "\n".join(md)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper-ready stats, CIs, McNemar tests, and examples.")
    parser.add_argument("--results-dir", type=Path, required=True, help="Directory with experiment_metrics.json & predictions.json.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data", help="Dataset directory.")
    parser.add_argument("--n-boot", type=int, default=5000, help="Bootstrap resamples (default: 5000).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for bootstrap.")
    args = parser.parse_args()

    metrics_path = args.results_dir / "experiment_metrics.json"
    preds_path = args.results_dir / "predictions.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    preds = json.loads(preds_path.read_text(encoding="utf-8"))

    triplets_items = load_dataset_items(DATASET_SPECS["triplets_cocolofa8"], args.data_dir)
    cocolofa_items = load_dataset_items(DATASET_SPECS["cocolofa_full"], args.data_dir)
    sf_items = load_dataset_items(DATASET_SPECS["scheme_foils"], args.data_dir)

    models = list(preds["cocolofa_full"].keys())
    baselines = [m for m in models if m != "Hybrid_VBC"]

    md_parts: list[str] = []
    json_out: dict = {"model": metrics.get("model"), "run_config": metrics.get("run_config", {})}

    md_parts.append(f"# Final Held-Out Test Analysis — `{metrics.get('model')}` (`tau = {metrics.get('run_config', {}).get('valid_skip_threshold')}`)\n")
    md_parts.append(f"*Bootstrap 95% CIs computed with B = {args.n_boot:,} resamples (seed = {args.seed}); exact two-sided McNemar tests.*\n")

    # 1. Context Triplets (Combined, original_v1, blind_v2)
    md_parts.append("## 1. Context Triplets (`triplets_cocolofa8`)\n")
    json_out["triplets_cocolofa8"] = {}
    for label, sub in (
        ("Combined (N=336 / 112 triplets)", triplets_items),
        ("original_v1 (N=96 / 32 triplets)", [it for it in triplets_items if it.get("split") == "original_v1"]),
        ("blind_v2 (N=240 / 80 triplets)", [it for it in triplets_items if it.get("split") == "blind_v2"]),
    ):
        md_parts.append(f"### {label}")
        tbl, st = compute_triplet_table(sub, preds["triplets_cocolofa8"], models, args.n_boot, args.seed)
        md_parts.append(tbl + "\n")
        json_out["triplets_cocolofa8"][label] = st

    # McNemar on blind_v2 and combined
    md_parts.append("### Exact McNemar Tests — `triplets_cocolofa8` (`blind_v2`, N=240 / 80 triplets)")
    blind_items = [it for it in triplets_items if it.get("split") == "blind_v2"]
    json_out["mcnemar"] = {}
    for mode in ("accuracy", "valid_non_fp", "css"):
        tbl, mc = compute_mcnemar_table("Hybrid_VBC", baselines, blind_items, preds["triplets_cocolofa8"], mode)
        md_parts.append(tbl + "\n")
        json_out["mcnemar"][f"triplets_blind_v2_{mode}"] = mc

    # 2. CoCoLoFa Full Held-Out Test (N=798)
    md_parts.append("## 2. CoCoLoFa Full Held-Out Test (`cocolofa_full`, N=798: 481 fallacies + 317 Valid)\n")
    cf_lines = [
        "| Model | 8-Cls Macro-F1 (95% CI) | Overall Acc (95% CI) | Native Valid FPR (95% CI) | Fallacy Recall | FN->Valid | Calls/Item |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    json_out["cocolofa_full"] = {}
    for m in models:
        m_preds = preds["cocolofa_full"][m]
        p_by_id = {p["instance_id"]: p for p in m_preds}
        y_true = [to_coarse_label(it["true_label"]) for it in cocolofa_items]
        y_pred = [to_coarse_label(p_by_id[it["id"]]["predicted_label"]) for it in cocolofa_items]
        f1_ci = bootstrap_ci_macro_f1(y_true, y_pred, COCOLOFA_FALLACY_CLASSES, n_boot=args.n_boot, seed=args.seed)
        acc_flags = [1 if t == p else 0 for t, p in zip(y_true, y_pred)]
        acc_ci = bootstrap_ci_binary(acc_flags, n_boot=args.n_boot, seed=args.seed)
        valid_fp_flags = [1 if is_fallacy_label(p) else 0 for t, p in zip(y_true, y_pred) if t == "Valid"]
        fpr_ci = bootstrap_ci_binary(valid_fp_flags, n_boot=args.n_boot, seed=args.seed)

        fall_items = [(t, p) for t, p in zip(y_true, y_pred) if t != "Valid"]
        fall_rec = sum(1 for t, p in fall_items if t == p) / len(fall_items)
        fn_valid = sum(1 for t, p in fall_items if p == "Valid") / len(fall_items)
        calls = metrics["cocolofa_full"][m].get("inference_stats", {}).get("calls_per_item", 0.0)

        cf_lines.append(
            f"| {m} | {fmt_ci(*f1_ci)} | {fmt_ci(*acc_ci)} | {fmt_ci(*fpr_ci)} | "
            f"{fall_rec*100:.1f}% | {fn_valid*100:.1f}% | {calls:.2f} |"
        )
        json_out["cocolofa_full"][m] = {
            "macro_f1_ci": [round(x, 4) for x in f1_ci],
            "overall_acc_ci": [round(x, 4) for x in acc_ci],
            "valid_fpr_ci": [round(x, 4) for x in fpr_ci],
            "fallacy_recall": round(fall_rec, 4),
            "fn_to_valid": round(fn_valid, 4),
            "calls_per_item": calls,
        }
    md_parts.append("\n".join(cf_lines) + "\n")

    md_parts.append("### Exact McNemar Tests — `cocolofa_full` (N=798)")
    for mode in ("accuracy", "valid_non_fp"):
        tbl, mc = compute_mcnemar_table("Hybrid_VBC", baselines, cocolofa_items, preds["cocolofa_full"], mode)
        md_parts.append(tbl + "\n")
        json_out["mcnemar"][f"cocolofa_full_{mode}"] = mc

    # 3. Scheme Foils (N=655)
    md_parts.append("## 3. Scheme Foils (`scheme_foils`, N=655)\n")
    sf_lines = [
        "| Model | Scheme Foils FPR (95% CI) | Native CoCoLoFa FPR | Delta FPR | Calls/Item |",
        "|---|---:|---:|---:|---:|",
    ]
    json_out["scheme_foils"] = {}
    for m in models:
        m_preds = preds["scheme_foils"][m]
        p_by_id = {p["instance_id"]: p for p in m_preds}
        fp_flags = [1 if is_fallacy_label(p_by_id[it["id"]]["predicted_label"]) else 0 for it in sf_items]
        sf_ci = bootstrap_ci_binary(fp_flags, n_boot=args.n_boot, seed=args.seed)
        nat_fpr = json_out["cocolofa_full"][m]["valid_fpr_ci"][0]
        delta_pp = (sf_ci[0] - nat_fpr) * 100.0
        calls = metrics["scheme_foils"][m].get("inference_stats", {}).get("calls_per_item", 0.0)
        sf_lines.append(f"| {m} | {fmt_ci(*sf_ci)} | {nat_fpr*100:.1f}% | {delta_pp:+.1f} pp | {calls:.2f} |")
        json_out["scheme_foils"][m] = {
            "foil_fpr_ci": [round(x, 4) for x in sf_ci],
            "delta_fpr_pp": round(delta_pp, 2),
            "calls_per_item": calls,
        }
    md_parts.append("\n".join(sf_lines) + "\n")

    md_parts.append("### Exact McNemar Tests — `scheme_foils` (N=655)")
    tbl, mc = compute_mcnemar_table("Hybrid_VBC", baselines, sf_items, preds["scheme_foils"], "valid_non_fp")
    md_parts.append(tbl + "\n")
    json_out["mcnemar"]["scheme_foils_valid_non_fp"] = mc

    # 4. Inference Cost & Token Efficiency Table (CoCoLoFa Full Test N=798)
    md_parts.append("## 4. Inference Cost & Token Usage (`cocolofa_full`, N=798)\n")
    cost_lines = [
        "| Model | Calls/Item | Total Requests | Avg Prompt Tok | Avg Compl Tok | Avg Total Tok/Call | Est. Tok/Item | Avg Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in models:
        st = metrics["cocolofa_full"][m].get("inference_stats", {})
        calls = st.get("calls_per_item", 0.0)
        tot_req = st.get("total_requests", 0)
        pt = st.get("mean_prompt_tokens")
        ct = st.get("mean_completion_tokens")
        tt = st.get("mean_total_tokens")
        lat = st.get("mean_latency_ms")
        tok_item = (tt * calls) if tt is not None else 0.0
        cost_lines.append(
            f"| {m} | {calls:.2f} | {tot_req} | "
            f"{f'{pt:.1f}' if pt is not None else 'n/a'} | "
            f"{f'{ct:.1f}' if ct is not None else 'n/a'} | "
            f"{f'{tt:.1f}' if tt is not None else 'n/a'} | "
            f"{f'{tok_item:.1f}' if tt is not None else '0.0'} | "
            f"{f'{lat:.1f}' if lat is not None else 'n/a'} |"
        )
    md_parts.append("\n".join(cost_lines) + "\n")

    # 5. Per-class F1 on CoCoLoFa Full Test
    md_parts.append("## 5. Per-Class F1 on `cocolofa_full` (N=798)\n")
    pc_lines = [
        "| Fallacy Class | " + " | ".join(models) + " |",
        "|---|" + "---:|" * len(models),
    ]
    for cls in sorted(COCOLOFA_FALLACY_CLASSES):
        vals = " | ".join(f"{metrics['cocolofa_full'][m]['per_class_f1'].get(cls, 0.0)*100:.1f}%" for m in models)
        pc_lines.append(f"| {cls} | {vals} |")
    md_parts.append("\n".join(pc_lines) + "\n")

    # 6. Walkthrough Examples
    md_parts.append(find_walkthrough_examples(triplets_items, cocolofa_items, sf_items, preds))

    md_text = "\n".join(md_parts)
    out_md = args.results_dir / "final_test_analysis.md"
    out_json = args.results_dir / "final_test_analysis.json"
    out_md.write_text(md_text, encoding="utf-8")
    out_json.write_text(json.dumps(json_out, indent=2), encoding="utf-8")
    print(f"Saved paper analysis Markdown -> {out_md}")
    print(f"Saved paper analysis JSON     -> {out_json}")


if __name__ == "__main__":
    main()
