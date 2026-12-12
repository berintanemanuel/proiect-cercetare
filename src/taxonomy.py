"""Taxonomy of reasoning schemes, fallacy classes, verification questions, and label normalizers."""

import re

# All 11 target fallacy classes (8 from CoCoLoFa + 3 from Lab 3 / LOGIC)
FALLACY_CLASSES: tuple[str, ...] = (
    "Appeal to Authority",
    "Appeal to Majority",
    "False Dilemma",
    "Hasty Generalization",
    "Slippery Slope",
    "False Cause",
    "Faulty Analogy",
    "Ad Hominem",
    "Appeal to Nature",
    "Appeal to Tradition",
    "Appeal to Worse Problems",
)

# The 8 fallacy classes present in the CoCoLoFa benchmark
COCOLOFA_FALLACY_CLASSES: tuple[str, ...] = (
    "Appeal to Authority",
    "Appeal to Majority",
    "False Dilemma",
    "Hasty Generalization",
    "Slippery Slope",
    "Appeal to Nature",
    "Appeal to Tradition",
    "Appeal to Worse Problems",
)

# 1-to-1 mapping from neutral argumentation scheme ID to fallacy class
SCHEME_TO_FALLACY: dict[str, str] = {
    "authority_citation": "Appeal to Authority",
    "popular_consensus": "Appeal to Majority",
    "disjunctive_framing": "False Dilemma",
    "sample_generalization": "Hasty Generalization",
    "consequence_chain": "Slippery Slope",
    "causal_claim": "False Cause",
    "analogical_comparison": "Faulty Analogy",
    "speaker_critique": "Ad Hominem",
    "naturalness_appeal": "Appeal to Nature",
    "tradition_appeal": "Appeal to Tradition",
    "relative_privation": "Appeal to Worse Problems",
}

FALLACY_TO_SCHEME: dict[str, str] = {
    fallacy: scheme for scheme, fallacy in SCHEME_TO_FALLACY.items()
}

# Neutral descriptions of each reasoning pattern for Step 1 (avoids fallacy bias)
SCHEME_DESCRIPTIONS: dict[str, str] = {
    "authority_citation": "Citing an expert, specialist, institution, or authority figure to support a claim.",
    "popular_consensus": "Appealing to what most people do, believe, vote for, or adopt as evidence for a claim.",
    "disjunctive_framing": "Presenting an either-or choice between two options or outcomes.",
    "sample_generalization": "Drawing a general conclusion about a group, category, or phenomenon based on observed examples or a sample.",
    "consequence_chain": "Predicting that an initial action will trigger a chain of subsequent events leading to an extreme outcome.",
    "causal_claim": "Arguing that one event or action caused another based on timing or observed correlation.",
    "analogical_comparison": "Comparing two different situations or domains to argue that what holds in one also holds in the other.",
    "speaker_critique": "Questioning or rejecting a claim by pointing to the personal attributes, past actions, or background of the speaker.",
    "naturalness_appeal": "Arguing that something is good, right, safer, or acceptable because it is natural (or bad/wrong because it is unnatural).",
    "tradition_appeal": "Arguing that a practice, rule, or belief is right or should be kept because it has traditionally been done or held that way for a long time.",
    "relative_privation": "Arguing that a complaint or issue should be set aside because a more severe problem exists.",
}

# The 2 critical verification questions checked against context in Step 2
# (q_i_1 = primary affirmative warrant; q_i_2 = secondary defeater/disqualifier check)
SCHEME_QUESTIONS: dict[str, list[tuple[str, str]]] = {
    "authority_citation": [
        ("q_1_1", "Does the cited source possess verified, relevant expertise or recognized authority in the specific domain of the claim?"),
        ("q_1_2", "Is the cited claim free from disqualifying bias or conflicts of interest, and consistent with supporting evidence or broader consensus in that field?"),
    ],
    "popular_consensus": [
        ("q_2_1", "Is the claimed majority view, vote, or widespread adoption substantively established and logically relevant to the type of conclusion being drawn?"),
        ("q_2_2", "Does independent factual, practical, or domain-relevant evidence support—or remain consistent with—the conclusion, without counter-evidence that undermines the popular view?"),
    ],
    "disjunctive_framing": [
        ("q_3_1", "Are the presented options genuinely mutually exclusive and exhaustive under the actual constraints of the situation?"),
        ("q_3_2", "Are viable middle-ground compromises, gradations, or additional alternatives genuinely unavailable or ruled out?"),
    ],
    "sample_generalization": [
        ("q_4_1", "Is the observed sample or set of cases sufficiently large and broad to support the scope of the generalization?"),
        ("q_4_2", "Is the sample representative of the target population, free from selection bias, cherry-picking, or unaddressed counterexamples?"),
    ],
    "consequence_chain": [
        ("q_5_1", "Is each transition in the predicted chain of consequences supported by a substantiated causal, institutional, or precedential mechanism?"),
        ("q_5_2", "Are effective safeguards, limits, or intervening factors that would halt the escalation demonstrably absent or insufficient?"),
    ],
    "causal_claim": [
        ("q_6_1", "Is there a substantiated causal mechanism or systematic evidence showing that the proposed cause actually produced the effect, beyond mere timing or correlation?"),
        ("q_6_2", "Are plausible alternative explanations—such as a confounding factor, reverse causation, or coincidence—adequately ruled out?"),
    ],
    "analogical_comparison": [
        ("q_7_1", "Do the two compared cases share the specific structural properties that are relevant to the conclusion under the given circumstances?"),
        ("q_7_2", "Are the two compared cases free from critical differences (disanalogies) that would undermine transferring the conclusion from one to the other?"),
    ],
    "speaker_critique": [
        ("q_8_1", "Does evaluating the criticized claim materially depend on the speaker's personal credibility, trustworthiness, or relevant competence rather than on independently verifiable evidence?"),
        ("q_8_2", "Is the cited personal conduct, track record, or inconsistency factually substantiated and directly pertinent to the specific claim being questioned?"),
    ],
    "naturalness_appeal": [
        ("q_9_1", "Is the claimed advantage, legitimacy, or undesirability of the option backed by substantive functional, empirical, or normative evidence independent of its being labeled 'natural' or 'unnatural'?"),
        ("q_9_2", "Are significant harms, limitations, or downsides of the favored option—as well as relevant merits of the rejected alternative—adequately ruled out or accounted for?"),
    ],
    "tradition_appeal": [
        ("q_10_1", "Are there substantive, currently applicable functional, institutional, or practical reasons that continue to justify keeping the established practice beyond its age or longevity alone?"),
        ("q_10_2", "Does the established practice remain effective under current conditions, without demonstrated harms or superior alternatives that outweigh the costs of changing it?"),
    ],
    "relative_privation": [
        ("q_11_1", "Do the two issues genuinely compete for the same limited resources, capacity, or decision-making authority?"),
        ("q_11_2", "Does acting on the smaller issue directly delay or impede resolving the more urgent problem, ruling out independent or concurrent handling?"),
    ],
}


def is_fallacy_label(label: str) -> bool:
    """Return True if label is one of the 11 fallacy classes."""
    return label in FALLACY_CLASSES


def to_coarse_label(fine_label: str) -> str:
    """Map both 'Valid' and 'Not Enough Context' to 'Valid' for standard evaluation."""
    if fine_label in ("Valid", "Not Enough Context"):
        return "Valid"
    return fine_label


def normalize_fallacy_label(raw: str) -> str:
    """Normalize noisy LLM label strings to canonical fallacy or non-fallacy names."""
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", str(raw)).strip().lower()
    cleaned = " ".join(cleaned.split())

    if "not enough context" in cleaned or "insufficient context" in cleaned:
        return "Not Enough Context"
    if cleaned in ("valid", "none", "no fallacy", "non fallacious") or "valid argument" in cleaned:
        return "Valid"

    if "authority" in cleaned:
        return "Appeal to Authority"
    if "majority" in cleaned or "bandwagon" in cleaned or "popularity" in cleaned or "ad populum" in cleaned:
        return "Appeal to Majority"
    if "dilemma" in cleaned or "dichotomy" in cleaned or "either or" in cleaned or "black and white" in cleaned:
        return "False Dilemma"
    if "generalization" in cleaned or "generalisation" in cleaned or "hasty" in cleaned:
        return "Hasty Generalization"
    if "slippery" in cleaned or "slope" in cleaned:
        return "Slippery Slope"
    if "false cause" in cleaned or "post hoc" in cleaned or "causal" in cleaned:
        return "False Cause"
    if "analogy" in cleaned or "analogical" in cleaned:
        return "Faulty Analogy"
    if "hominem" in cleaned or "personal attack" in cleaned or "tu quoque" in cleaned:
        return "Ad Hominem"
    if "nature" in cleaned or "natural" in cleaned:
        return "Appeal to Nature"
    if "tradition" in cleaned or "antiquity" in cleaned:
        return "Appeal to Tradition"
    if "worse problem" in cleaned or "relative privation" in cleaned or "whataboutism" in cleaned:
        return "Appeal to Worse Problems"

    if "valid" in cleaned or "non fallacious" in cleaned:
        return "Valid"

    return str(raw).strip()


def normalize_scheme_id(raw: str, allowed_schemes: set[str] | None = None) -> str:
    """Extract canonical scheme ID from LLM output, or 'none' if none matches."""
    cleaned = str(raw).strip().lower()
    candidates = allowed_schemes if allowed_schemes is not None else set(SCHEME_TO_FALLACY.keys())
    for scheme_id in SCHEME_TO_FALLACY:
        if scheme_id in candidates and scheme_id in cleaned:
            return scheme_id
    return "none"


def normalize_verification_state(raw: str) -> str:
    """Normalize verification answer to 'Satisfied', 'Violated', or 'Not Mentioned'."""
    cleaned = str(raw).strip().lower().replace("-", " ").replace("_", " ")
    words = set(cleaned.split())

    if "not mentioned" in cleaned or "unmentioned" in cleaned or "unknown" in cleaned or "insufficient" in cleaned:
        return "Not Mentioned"
    if "violated" in cleaned or "failed" in cleaned or "contradicted" in cleaned or "no" in words or "false" in words:
        return "Violated"
    if "satisfied" in cleaned or "supported" in cleaned or "confirmed" in cleaned or "yes" in words or "true" in words:
        return "Satisfied"
    return "Not Mentioned"
