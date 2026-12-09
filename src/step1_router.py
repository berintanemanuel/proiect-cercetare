"""Pure-Python precomputed Step 1 scheme router for Hybrid VBC (encoder Step 1 + LLM Step 2)."""

import json
from pathlib import Path

from src.taxonomy import (
    COCOLOFA_FALLACY_CLASSES,
    FALLACY_TO_SCHEME,
    SCHEME_TO_FALLACY,
    normalize_fallacy_label,
    normalize_scheme_id,
    to_coarse_label,
)


def build_step1_record_from_probs(
    probs_by_label: dict[str, float],
    candidate_classes: tuple[str, ...] = COCOLOFA_FALLACY_CLASSES,
) -> dict:
    """Convert a label-probability dict (fallacy classes + 'Valid') into a standardized Step 1 routing record."""
    required_labels = tuple(candidate_classes) + ("Valid",)
    missing = [lbl for lbl in required_labels if lbl not in probs_by_label]
    if missing:
        raise ValueError(f"Missing probabilities for required labels: {missing}")

    fallacy_probs: list[tuple[str, str, float]] = []
    for cls in candidate_classes:
        if cls not in FALLACY_TO_SCHEME:
            raise ValueError(f"Unknown fallacy class without scheme mapping: {cls!r}")
        prob = float(probs_by_label[cls])
        if prob < 0.0:
            raise ValueError(f"Negative probability for {cls!r}: {prob}")
        fallacy_probs.append((cls, FALLACY_TO_SCHEME[cls], prob))

    valid_prob = float(probs_by_label["Valid"])
    if valid_prob < 0.0:
        raise ValueError(f"Negative probability for 'Valid': {valid_prob}")

    ranked = sorted(fallacy_probs, key=lambda row: (-row[2], row[1]))
    p1 = ranked[0][1] if len(ranked) >= 1 else "none"
    p2 = ranked[1][1] if len(ranked) >= 2 else "none"
    p1_prob = ranked[0][2] if len(ranked) >= 1 else 0.0
    p2_prob = ranked[1][2] if len(ranked) >= 2 else 0.0

    all_probs = [(cls, prob) for cls, _, prob in fallacy_probs] + [("Valid", valid_prob)]
    encoder_predicted_label = max(all_probs, key=lambda pair: pair[1])[0]
    scheme_probs = {scheme_id: round(prob, 6) for _, scheme_id, prob in ranked}

    rationale = (
        f"Encoder top-2: {p1} ({p1_prob:.2f}), {p2} ({p2_prob:.2f}); "
        f"P(Valid)={valid_prob:.2f}"
    )
    return {
        "primary_scheme": p1,
        "secondary_scheme": p2,
        "candidate_schemes": [s for s in (p1, p2) if s != "none"],
        "rationale": rationale,
        "encoder_predicted_label": encoder_predicted_label,
        "encoder_valid_prob": round(valid_prob, 6),
        "encoder_scheme_probs": scheme_probs,
    }


class PrecomputedStep1Router:
    """Loads precomputed encoder Step 1 routing predictions without requiring torch or transformers."""

    def __init__(
        self,
        predictions_path: str | Path,
        valid_skip_threshold: float | None = None,
    ) -> None:
        if valid_skip_threshold is not None and not (0.0 <= float(valid_skip_threshold) <= 1.0):
            raise ValueError(
                f"valid_skip_threshold must be between 0.0 and 1.0, got {valid_skip_threshold!r}"
            )
        self.predictions_path = Path(predictions_path)
        self.valid_skip_threshold = (
            float(valid_skip_threshold) if valid_skip_threshold is not None else None
        )
        raw = json.loads(self.predictions_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "predictions" not in raw or not isinstance(raw["predictions"], dict):
            raise ValueError(
                f"Invalid Step 1 predictions JSON at {self.predictions_path}: expected top-level 'predictions' dict."
            )
        self.metadata: dict = raw.get("metadata", {}) if isinstance(raw.get("metadata"), dict) else {}
        self.predictions: dict[str, dict] = raw["predictions"]

    def _lookup(self, item: dict) -> dict:
        item_id = item["id"]
        if item_id not in self.predictions:
            raise KeyError(
                f"Instance ID {item_id!r} not found in precomputed Step 1 predictions ({self.predictions_path})."
            )
        return self.predictions[item_id]

    def route(
        self,
        item: dict,
        candidate_classes: tuple[str, ...] = COCOLOFA_FALLACY_CLASSES,
    ) -> dict:
        """Return Step 1 routing dict (top-2 allowed schemes, or empty when skipped by valid_skip_threshold)."""
        rec = self._lookup(item)
        valid_prob = float(rec.get("encoder_valid_prob", 0.0))
        if self.valid_skip_threshold is not None and valid_prob >= self.valid_skip_threshold:
            return {
                "primary_scheme": "none",
                "secondary_scheme": "none",
                "candidate_schemes": [],
                "rationale": (
                    f"Encoder confidence gate skipped Step 2 "
                    f"(P(Valid)={valid_prob:.3f} >= {self.valid_skip_threshold:.3f})."
                ),
            }

        allowed_schemes = {
            s_id for s_id, fallacy in SCHEME_TO_FALLACY.items() if fallacy in candidate_classes
        }
        scheme_probs = rec.get("encoder_scheme_probs")
        if isinstance(scheme_probs, dict) and scheme_probs:
            ranked_allowed = sorted(
                (
                    (s_id, float(prob))
                    for s_id, prob in scheme_probs.items()
                    if s_id in allowed_schemes
                ),
                key=lambda pair: (-pair[1], pair[0]),
            )
            p1 = ranked_allowed[0][0] if len(ranked_allowed) >= 1 else "none"
            p2 = ranked_allowed[1][0] if len(ranked_allowed) >= 2 else "none"
        else:
            p1 = normalize_scheme_id(rec.get("primary_scheme", ""), allowed_schemes=allowed_schemes)
            p2 = normalize_scheme_id(
                rec.get("secondary_scheme", ""),
                allowed_schemes=allowed_schemes - {p1},
            )

        return {
            "primary_scheme": p1,
            "secondary_scheme": p2,
            "candidate_schemes": [s for s in (p1, p2) if s != "none"],
            "rationale": str(rec.get("rationale") or ""),
        }

    def predict_pure_encoder(self, item: dict, model_name: str = "Pure_DeBERTa") -> dict:
        """Return a standardized zero-LLM-call prediction dict from the encoder's direct argmax."""
        rec = self._lookup(item)
        fine_label = normalize_fallacy_label(rec.get("encoder_predicted_label", "Valid"))
        coarse_label = to_coarse_label(fine_label)
        detected_scheme = FALLACY_TO_SCHEME.get(coarse_label, "none")
        return {
            "instance_id": item["id"],
            "model_name": model_name,
            "predicted_fine_label": fine_label,
            "predicted_label": coarse_label,
            "detected_scheme": detected_scheme,
            "primary_scheme": str(rec.get("primary_scheme") or "none"),
            "secondary_scheme": str(rec.get("secondary_scheme") or "none"),
            "verifications": [],
            "violated_question_id": None,
            "warrant_fallback_triggered": False,
            "explanation": str(rec.get("rationale") or ""),
        }
