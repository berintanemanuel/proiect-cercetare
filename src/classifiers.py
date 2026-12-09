"""Baseline and Verify-Before-Classify (VBC) fallacy classifiers."""

from src.llm_client import LLMClient
from src.step1_router import PrecomputedStep1Router
from src.taxonomy import (
    COCOLOFA_FALLACY_CLASSES,
    FALLACY_CLASSES,
    SCHEME_DESCRIPTIONS,
    SCHEME_QUESTIONS,
    SCHEME_TO_FALLACY,
    normalize_fallacy_label,
    normalize_scheme_id,
    normalize_verification_state,
    to_coarse_label,
)


def _format_input(item: dict) -> str:
    """Format an argument and its optional context for LLM prompts."""
    arg = str(item.get("argument") or "").strip()
    ctx = str(item.get("context") or "").strip()
    ctx_display = ctx if ctx else "[No additional context provided]"
    return f"Argument:\n{arg}\n\nContext:\n{ctx_display}"


def _format_argument_only(item: dict) -> str:
    """Format only the target argument text for context-blind Step 1 scheme routing."""
    arg = str(item.get("argument") or "").strip()
    return f"Argument:\n{arg}"


def decide_from_verifications(
    instantiated_scheme: str | None,
    verifications: list[dict],
    allow_abstention: bool = True,
) -> tuple[str, str | None, str | None]:
    """Formal Step 3 Waltonian decision rule over the instantiated scheme and its critical questions.

    Returns (predicted_fine_label, triggered_scheme_id, violated_question_id).
    """
    scheme = str(instantiated_scheme or "").strip().lower()
    if scheme == "none" or scheme not in SCHEME_TO_FALLACY:
        return "Valid", None, None

    q_ids = [q_id for q_id, _ in SCHEME_QUESTIONS[scheme]]
    by_q_id: dict[str, dict] = {}
    for v in verifications:
        if not isinstance(v, dict):
            continue
        q_key = str(v.get("question_id") or "").strip().lower()
        if q_key:
            by_q_id[q_key] = v

    states = {
        q_id: (
            normalize_verification_state(by_q_id[q_id.lower()].get("state", "Not Mentioned"))
            if q_id.lower() in by_q_id
            else "Not Mentioned"
        )
        for q_id in q_ids
    }

    for q_id in q_ids:
        if states[q_id] == "Violated":
            return SCHEME_TO_FALLACY[scheme], scheme, q_id

    if all(states[q_id] == "Satisfied" for q_id in q_ids):
        return "Valid", scheme, None

    if not allow_abstention:
        primary_q_id = q_ids[0]
        if states[primary_q_id] == "Satisfied":
            return "Valid", scheme, None
        return SCHEME_TO_FALLACY[scheme], scheme, primary_q_id

    return "Not Enough Context", scheme, None


def classify_zero_shot(
    item: dict,
    llm: LLMClient,
    candidate_classes: tuple[str, ...] = FALLACY_CLASSES,
) -> dict:
    """Baseline 1: Direct one-step zero-shot fallacy classification."""
    labels_str = ", ".join(f'"{c}"' for c in candidate_classes) + ', or "Valid"'
    system_prompt = (
        "You are an expert in informal logic and argument evaluation. "
        "Respond strictly with a valid JSON object."
    )
    user_prompt = (
        f"[ZERO-SHOT CLASSIFICATION]\n"
        f"Classify the following argument into one of these labels: {labels_str}.\n\n"
        f"{_format_input(item)}\n\n"
        f'Return JSON: {{"predicted_label": "<label>", "explanation": "<1-sentence reason>"}}'
    )

    resp = llm.complete_json(system_prompt, user_prompt)
    fine_label = normalize_fallacy_label(resp.get("predicted_label", "Valid"))
    return {
        "instance_id": item["id"],
        "model_name": "ZeroShot",
        "predicted_fine_label": fine_label,
        "predicted_label": to_coarse_label(fine_label),
        "detected_scheme": None,
        "verifications": [],
        "violated_question_id": None,
        "explanation": str(resp.get("explanation") or ""),
    }


def classify_cot(
    item: dict,
    llm: LLMClient,
    candidate_classes: tuple[str, ...] = FALLACY_CLASSES,
) -> dict:
    """Baseline 2: One-step Chain-of-Thought (CoT) reasoning before classification."""
    labels_str = ", ".join(f'"{c}"' for c in candidate_classes) + ', or "Valid"'
    system_prompt = (
        "You are an expert in informal logic. Reason step-by-step about the argument's "
        "premises, conclusion, and context before choosing a label. Respond strictly in JSON."
    )
    user_prompt = (
        f"[CHAIN-OF-THOUGHT CLASSIFICATION]\n"
        f"Analyze the following argument step-by-step and classify it into one of: {labels_str}.\n\n"
        f"{_format_input(item)}\n\n"
        f'Return JSON: {{"reasoning": "<step-by-step analysis>", "predicted_label": "<label>"}}'
    )

    resp = llm.complete_json(system_prompt, user_prompt)
    fine_label = normalize_fallacy_label(resp.get("predicted_label", "Valid"))
    return {
        "instance_id": item["id"],
        "model_name": "CoT",
        "predicted_fine_label": fine_label,
        "predicted_label": to_coarse_label(fine_label),
        "detected_scheme": None,
        "verifications": [],
        "violated_question_id": None,
        "explanation": str(resp.get("reasoning") or ""),
    }


def run_vbc_step1(
    item: dict,
    llm: LLMClient,
    candidate_classes: tuple[str, ...] = FALLACY_CLASSES,
) -> dict:
    """VBC Step 1: Context-blind routing to the top-2 candidate argumentation schemes."""
    allowed_schemes = {
        s_id for s_id, fallacy in SCHEME_TO_FALLACY.items() if fallacy in candidate_classes
    }
    schemes_list = "\n".join(
        f'- "{s_id}": {desc}'
        for s_id, desc in SCHEME_DESCRIPTIONS.items()
        if s_id in allowed_schemes
    )
    system_prompt = (
        "You are an argumentation analyst. Identify the two closest general reasoning structures "
        "used by the target Argument's author to support their own claim. "
        "Do NOT judge whether the argument is valid or flawed yet. Respond strictly in JSON."
    )
    user_prompt = (
        f"[VBC STEP 1: TOP-2 SCHEME ROUTING]\n"
        f"Select the top-2 closest reasoning patterns used by the target Argument's author to support their own claim "
        f"(primary_scheme and secondary_scheme, must be distinct scheme_ids from the list). "
        f"Do NOT select a pattern that the target Argument's author is only quoting, questioning, or criticizing from someone else rather than using themselves:\n"
        f"{schemes_list}\n\n"
        f"{_format_argument_only(item)}\n\n"
        f'Return JSON: {{"primary_scheme": "<best matching scheme_id from list>", '
        f'"secondary_scheme": "<second best matching scheme_id from list>", '
        f'"rationale": "<brief explanation>"}}'
    )

    resp = llm.complete_json(system_prompt, user_prompt)
    p1 = normalize_scheme_id(resp.get("primary_scheme", ""), allowed_schemes=allowed_schemes)
    p2 = normalize_scheme_id(
        resp.get("secondary_scheme", ""),
        allowed_schemes=allowed_schemes - {p1},
    )
    rationale = str(resp.get("rationale") or "")
    return {
        "primary_scheme": p1,
        "secondary_scheme": p2,
        "candidate_schemes": [s for s in (p1, p2) if s != "none"],
        "rationale": rationale,
    }


def _normalize_instantiated_scheme(raw: object, candidate_schemes: list[str]) -> str:
    """Normalize Step 2 instantiated_scheme strictly against candidate_schemes, falling back to 'none'."""
    cleaned = str(raw or "").strip().lower().strip("\"' .")
    if not cleaned or cleaned in ("none", "neither", "null", "n/a"):
        return "none"
    if cleaned.startswith(("none ", "none:", "none(", "none,", "none-", "neither ")):
        return "none"
    allowed = set(candidate_schemes)
    if cleaned in allowed:
        return cleaned
    return normalize_scheme_id(cleaned, allowed_schemes=allowed)


def run_vbc_step2(
    item: dict,
    scheme_ids: list[str] | str,
    llm: LLMClient,
    allow_abstention: bool | None = None,
) -> dict:
    """VBC Step 2: Reconstruct the author's inference, select the instantiated scheme, and verify its 2 CQs."""
    raw_ids = [scheme_ids] if isinstance(scheme_ids, str) else list(scheme_ids)
    valid_schemes = list(dict.fromkeys(s_id for s_id in raw_ids if s_id in SCHEME_QUESTIONS))
    if not valid_schemes:
        return {
            "author_premise": "",
            "author_conclusion": "",
            "instantiated_scheme": "none",
            "verifications": [],
        }

    has_context = bool(str(item.get("context") or "").strip())
    abstention_mode = (not has_context) if allow_abstention is None else allow_abstention

    scheme_blocks: list[str] = []
    for s_id in valid_schemes:
        desc = SCHEME_DESCRIPTIONS.get(s_id, "")
        q_lines = "\n".join(f'  - {q_id}: "{q_text}"' for q_id, q_text in SCHEME_QUESTIONS[s_id])
        scheme_blocks.append(f'Scheme "{s_id}" ({desc}):\n{q_lines}')
    questions_block = "\n\n".join(scheme_blocks)
    scheme_choices = "|".join(valid_schemes + ["none"])

    op1_block = (
        "Operation 1 - Reconstruct the Author's Inference:\n"
        '- "author_premise": Concisely state the grounds or reason offered by the target Argument\'s author '
        '(or "" if no supporting premise is offered).\n'
        '- "author_conclusion": Concisely state the claim or conclusion drawn by the target Argument\'s author.\n\n'
    )
    op2_block = (
        "Operation 2 - Select Instantiated Scheme:\n"
        f'- "instantiated_scheme": Select the single candidate scheme from {{{", ".join(valid_schemes)}}} '
        "that is actually instantiated by the author's reconstructed premise-to-conclusion link, "
        'or "none" if none of the candidate schemes is instantiated by the author\'s own inference '
        "(for instance, when the author only reports, questions, or refutes someone else's reasoning, "
        "or makes a claim without relying on a candidate scheme's inferential link).\n\n"
    )

    if abstention_mode:
        op3_block = (
            "Operation 3 - Critical-Question Verification (judge strictly against the Argument alone; "
            "external context is absent):\n"
            '- If "instantiated_scheme" is "none", return "verifications": [].\n'
            '- Otherwise, verify ONLY the 2 critical questions belonging to "instantiated_scheme":\n'
            '  - "Satisfied": Concrete factual, empirical, or domain-relevant substantiation within the Argument '
            "itself confirms the critical requirement holds (merely asserting a scheme's premise does NOT satisfy its warrant).\n"
            '  - "Violated": The Argument itself explicitly contradicts or self-violates the critical requirement '
            "on its face (do NOT mark Violated merely because external supporting context is absent).\n"
            '  - "Not Mentioned": Resolving the critical requirement depends on external facts absent from the '
            "supplied text (primary epistemic abstention state when external context is absent).\n\n"
        )
    else:
        op3_block = (
            "Operation 3 - Critical-Question Verification (judge strictly against the supplied Argument and Context):\n"
            '- If "instantiated_scheme" is "none", return "verifications": [].\n'
            '- Otherwise, verify ONLY the 2 critical questions belonging to "instantiated_scheme":\n'
            '  - "Satisfied": Concrete factual, empirical, or domain-relevant substantiation in the supplied text '
            "confirms the critical requirement holds (merely asserting a scheme's premise does NOT satisfy its warrant).\n"
            '  - "Violated": Either the supplied text/context contradicts the critical requirement, OR the author '
            "relies on the scheme's premise to draw a conclusion without concrete substantiation satisfying "
            "the requirement (unmet burden of proof).\n"
            '  - "Not Mentioned": Resolving the critical requirement depends on external facts absent from the '
            "supplied text (avoid on primary warrants unless genuinely undecidable).\n\n"
        )

    system_prompt = (
        "You are a careful informal-logic analyst and argument verifier. "
        "First reconstruct the target Argument author's own premise and conclusion, "
        "then determine which candidate argumentation scheme (if any) is actually instantiated "
        "by that premise-to-conclusion link, and finally verify only that instantiated scheme's "
        "critical questions strictly against concrete evidence. Respond strictly in JSON."
    )
    user_prompt = (
        f"[VBC STEP 2: ARGUMENT RECONSTRUCTION & CRITICAL QUESTION VERIFICATION]\n"
        f"Candidate Argumentation Schemes: {', '.join(valid_schemes)}\n\n"
        f"{op1_block}"
        f"{op2_block}"
        f"{op3_block}"
        f"Candidate Schemes and Critical Questions:\n{questions_block}\n\n"
        f"{_format_input(item)}\n\n"
        f'Return JSON: {{"author_premise": "<grounds offered by author>", '
        f'"author_conclusion": "<claim drawn by author>", '
        f'"instantiated_scheme": "{scheme_choices}", '
        f'"verifications": [{{"scheme_id": "<instantiated_scheme>", "question_id": "<q_id>", '
        f'"state": "Satisfied|Violated|Not Mentioned", "evidence": "<brief quote or reason>"}}]}}'
    )

    resp = llm.complete_json(system_prompt, user_prompt)
    author_premise = str(resp.get("author_premise") or "").strip()
    author_conclusion = str(resp.get("author_conclusion") or "").strip()
    instantiated_scheme = _normalize_instantiated_scheme(
        resp.get("instantiated_scheme"), valid_schemes
    )

    if instantiated_scheme == "none":
        return {
            "author_premise": author_premise,
            "author_conclusion": author_conclusion,
            "instantiated_scheme": "none",
            "verifications": [],
        }

    raw_verifs = resp.get("verifications", [])
    if not isinstance(raw_verifs, list):
        raw_verifs = []
    by_id = {
        str(v.get("question_id") or "").strip().lower(): v
        for v in raw_verifs
        if isinstance(v, dict)
    }

    results: list[dict] = []
    for q_id, q_text in SCHEME_QUESTIONS[instantiated_scheme]:
        matched = by_id.get(q_id.lower(), {})
        results.append(
            {
                "scheme_id": instantiated_scheme,
                "question_id": q_id,
                "question_text": q_text,
                "state": normalize_verification_state(matched.get("state", "Not Mentioned")),
                "evidence": str(matched.get("evidence") or ""),
            }
        )
    return {
        "author_premise": author_premise,
        "author_conclusion": author_conclusion,
        "instantiated_scheme": instantiated_scheme,
        "verifications": results,
    }


def classify_vbc(
    item: dict,
    llm: LLMClient,
    candidate_classes: tuple[str, ...] = FALLACY_CLASSES,
    allow_abstention: bool | None = None,
    step1_override: dict | None = None,
    model_name: str = "VBC",
) -> dict:
    """Proposed 3-Step Verify-Before-Classify (VBC) pipeline."""
    step1 = (
        step1_override
        if step1_override is not None
        else run_vbc_step1(item, llm, candidate_classes=candidate_classes)
    )
    p1 = step1["primary_scheme"]
    p2 = step1["secondary_scheme"]
    candidate_schemes = step1["candidate_schemes"]

    has_context = bool(str(item.get("context") or "").strip())
    effective_allow_abstention = (not has_context) if allow_abstention is None else allow_abstention
    if candidate_schemes:
        step2 = run_vbc_step2(item, candidate_schemes, llm, allow_abstention=effective_allow_abstention)
    else:
        step2 = {
            "author_premise": "",
            "author_conclusion": "",
            "instantiated_scheme": "none",
            "verifications": [],
        }

    author_premise = step2["author_premise"]
    author_conclusion = step2["author_conclusion"]
    instantiated_scheme = step2["instantiated_scheme"]
    verifications = step2["verifications"]

    fine_label, triggered_scheme, violated_q = decide_from_verifications(
        instantiated_scheme,
        verifications,
        allow_abstention=effective_allow_abstention,
    )
    detected_scheme = triggered_scheme or "none"

    violated_entry = (
        next((v for v in verifications if v["question_id"] == violated_q), None)
        if violated_q
        else None
    )
    warrant_fallback_triggered = bool(
        not effective_allow_abstention
        and violated_q is not None
        and (violated_entry is None or violated_entry.get("state") != "Violated")
    )

    if violated_q:
        failed_ev = violated_entry["evidence"] if violated_entry else ""
        if warrant_fallback_triggered:
            explanation = (
                f"Scheme '{detected_scheme}' lacked substantiated primary warrant on {violated_q} "
                f"(burden-of-proof fallback): {failed_ev}"
            )
        else:
            explanation = f"Scheme '{detected_scheme}' violated {violated_q}: {failed_ev}"
    elif fine_label == "Valid":
        if not candidate_schemes:
            explanation = f"No valid scheme detected ({step1['rationale']})."
        elif triggered_scheme is None:
            explanation = (
                "Reconstructed author inference does not instantiate any candidate scheme."
            )
        else:
            explanation = f"Scheme '{detected_scheme}' verified: critical warrant satisfied."
    else:
        explanation = (
            f"Scheme '{detected_scheme}' detected, but context does not mention required verification facts."
        )

    return {
        "instance_id": item["id"],
        "model_name": model_name,
        "predicted_fine_label": fine_label,
        "predicted_label": to_coarse_label(fine_label),
        "detected_scheme": detected_scheme,
        "primary_scheme": p1,
        "secondary_scheme": p2,
        "author_premise": author_premise,
        "author_conclusion": author_conclusion,
        "verifications": verifications,
        "violated_question_id": violated_q,
        "warrant_fallback_triggered": warrant_fallback_triggered,
        "explanation": explanation,
    }


def classify_hybrid_vbc(
    item: dict,
    llm: LLMClient,
    router: PrecomputedStep1Router,
    candidate_classes: tuple[str, ...] = COCOLOFA_FALLACY_CLASSES,
    allow_abstention: bool | None = None,
    model_name: str = "Hybrid_VBC",
) -> dict:
    """Hybrid VBC: precomputed encoder Step 1 routing paired with LLM Step 2 verification and Step 3."""
    step1 = router.route(item, candidate_classes=candidate_classes)
    return classify_vbc(
        item,
        llm,
        candidate_classes=candidate_classes,
        allow_abstention=allow_abstention,
        step1_override=step1,
        model_name=model_name,
    )


def classify_vbc_ablated(
    item: dict,
    llm: LLMClient,
    candidate_classes: tuple[str, ...] = FALLACY_CLASSES,
) -> dict:
    """Experiment 4 Ablation (VBC-NoStep2): Runs Step 1 scheme detection, skips Step 2 verification questions."""
    step1 = run_vbc_step1(item, llm, candidate_classes=candidate_classes)
    p1 = step1["primary_scheme"]
    p2 = step1["secondary_scheme"]
    candidate_schemes = step1["candidate_schemes"]
    detected_scheme = p1 if p1 != "none" else (candidate_schemes[0] if candidate_schemes else "none")

    if not candidate_schemes:
        return {
            "instance_id": item["id"],
            "model_name": "VBC_Ablated",
            "predicted_fine_label": "Valid",
            "predicted_label": "Valid",
            "detected_scheme": "none",
            "primary_scheme": p1,
            "secondary_scheme": p2,
            "verifications": [],
            "violated_question_id": None,
            "explanation": f"No valid scheme detected ({step1['rationale']}).",
        }

    schemes_summary = "\n".join(
        f"- {role}: {s_id} ({SCHEME_DESCRIPTIONS.get(s_id, '')})"
        for role, s_id in (("Primary Scheme", p1), ("Secondary Scheme", p2))
        if s_id != "none"
    )
    labels_str = ", ".join(f'"{c}"' for c in candidate_classes) + ', or "Valid"'
    system_prompt = (
        "You are an expert in informal logic. Given the argument, its context, and the detected "
        "reasoning schemes, classify the argument. Respond strictly in JSON."
    )
    user_prompt = (
        f"[VBC ABLATED STEP 3: DIRECT CLASSIFICATION FROM SCHEME]\n"
        f"Detected Reasoning Schemes:\n{schemes_summary}\n"
        f"Classify the argument into one of: {labels_str}.\n\n"
        f"{_format_input(item)}\n\n"
        f'Return JSON: {{"predicted_label": "<label>", "explanation": "<1-sentence reason>"}}'
    )

    resp = llm.complete_json(system_prompt, user_prompt)
    fine_label = normalize_fallacy_label(resp.get("predicted_label", "Valid"))
    return {
        "instance_id": item["id"],
        "model_name": "VBC_Ablated",
        "predicted_fine_label": fine_label,
        "predicted_label": to_coarse_label(fine_label),
        "detected_scheme": detected_scheme,
        "primary_scheme": p1,
        "secondary_scheme": p2,
        "verifications": [],
        "violated_question_id": None,
        "explanation": str(resp.get("explanation") or ""),
    }
