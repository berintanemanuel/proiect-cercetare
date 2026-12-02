"""Baseline and Verify-Before-Classify (VBC) fallacy classifiers."""

from src.llm_client import LLMClient
from src.taxonomy import (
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


_QUESTION_TO_SCHEME: dict[str, str] = {
    q_id.lower(): s_id for s_id, questions in SCHEME_QUESTIONS.items() for q_id, _ in questions
}


def decide_from_verifications(
    candidate_schemes: list[str] | str,
    verifications: list[dict],
    allow_abstention: bool = True,
) -> tuple[str, str | None, str | None]:
    """Formal Step 3 decision rule over candidate schemes and Step 2 verification states.

    Returns (predicted_fine_label, triggered_scheme_id, violated_question_id).
    """
    raw_schemes = [candidate_schemes] if isinstance(candidate_schemes, str) else list(candidate_schemes)
    schemes = list(dict.fromkeys(s for s in raw_schemes if s != "none" and s in SCHEME_TO_FALLACY))
    if not schemes:
        return "Valid", None, None

    by_scheme: dict[str, list[dict]] = {}
    for v in verifications:
        q_key = str(v.get("question_id") or "").strip().lower()
        s_id = v.get("scheme_id") or _QUESTION_TO_SCHEME.get(q_key)
        if s_id:
            by_scheme.setdefault(s_id, []).append(v)

    active_schemes = [
        s
        for s in schemes
        if not by_scheme.get(s) or any(v.get("used_by_author", True) is not False for v in by_scheme[s])
    ]
    if not active_schemes:
        return "Valid", None, None

    a1 = active_schemes[0]
    a2 = active_schemes[1] if len(active_schemes) > 1 else None

    v_a1 = by_scheme.get(a1, [])
    v_a2 = by_scheme.get(a2, []) if a2 else []

    for scheme, v_list in ((a1, v_a1), (a2, v_a2)):
        if not scheme:
            continue
        for v in v_list:
            if v.get("state") == "Violated":
                return SCHEME_TO_FALLACY[scheme], scheme, v.get("question_id")

    if (
        v_a1
        and all(v.get("state") == "Satisfied" for v in v_a1)
        and (not v_a2 or all(v.get("state") == "Satisfied" for v in v_a2))
    ):
        return "Valid", a1, None

    if not allow_abstention and v_a1:
        primary_q_id = SCHEME_QUESTIONS[a1][0][0].lower()
        primary_v = next(
            (v for v in v_a1 if str(v.get("question_id") or "").strip().lower() == primary_q_id),
            v_a1[0],
        )
        if primary_v.get("state") == "Satisfied":
            return "Valid", a1, None
        return SCHEME_TO_FALLACY[a1], a1, primary_v.get("question_id")

    return "Not Enough Context", a1, None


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
    """VBC Step 1: Route to the top-2 candidate schemes used by the target author and attribute stance."""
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
        "used by the target Argument's author to support their own claim, along with the author's stance. "
        "Do NOT judge whether the argument is valid or flawed yet. Respond strictly in JSON."
    )
    user_prompt = (
        f"[VBC STEP 1: TOP-2 SCHEME ROUTING & STANCE ATTRIBUTION]\n"
        f"Select the top-2 closest reasoning patterns used by the target Argument's author to support their own claim "
        f"(primary_scheme and secondary_scheme, must be distinct scheme_ids from the list). "
        f"Do NOT select a pattern that the target Argument's author is only quoting, questioning, or criticizing from someone else rather than using themselves:\n"
        f"{schemes_list}\n\n"
        f"Also classify author_stance as one of:\n"
        f'- "asserting": The author is making, endorsing, or defending an argument or claim themselves (including when replying to another comment using their own reasoning).\n'
        f'- "rebutting_or_quoting": The author is primarily quoting, questioning, summarizing, or refuting '
        f"someone else's claim.\n\n"
        f"{_format_argument_only(item)}\n\n"
        f'Return JSON: {{"primary_scheme": "<best matching scheme_id from list>", '
        f'"secondary_scheme": "<second best matching scheme_id from list>", '
        f'"author_stance": "asserting|rebutting_or_quoting", '
        f'"rationale": "<brief explanation>"}}'
    )

    resp = llm.complete_json(system_prompt, user_prompt)
    p1 = normalize_scheme_id(resp.get("primary_scheme", ""), allowed_schemes=allowed_schemes)
    p2 = normalize_scheme_id(
        resp.get("secondary_scheme", ""),
        allowed_schemes=allowed_schemes - {p1},
    )
    raw_stance = str(resp.get("author_stance") or "").strip().lower()
    stance = (
        "rebutting_or_quoting"
        if any(k in raw_stance for k in ("rebut", "quot", "refut", "question"))
        else "asserting"
    )
    rationale = str(resp.get("rationale") or "")
    return {
        "primary_scheme": p1,
        "secondary_scheme": p2,
        "candidate_schemes": [s for s in (p1, p2) if s != "none"],
        "author_stance": stance,
        "rationale": rationale,
    }


def _normalize_bool(val: object, default: bool = True) -> bool:
    """Normalize boolean or string flag values with a conservative default."""
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        cleaned = val.strip().lower()
        if cleaned in ("false", "no", "0", "unused", "not used"):
            return False
        if cleaned in ("true", "yes", "1", "used"):
            return True
    return default


def _extract_scheme_usage(
    resp: dict,
    raw_verifs: list,
    valid_schemes: list[str],
) -> dict[str, bool]:
    """Extract per-scheme used_by_author flags, defaulting to True if omitted."""
    usage = {s_id: True for s_id in valid_schemes}
    allowed_set = set(valid_schemes)
    explicit_schemes: set[str] = set()

    raw_usage = resp.get("scheme_usage")
    if isinstance(raw_usage, dict):
        for raw_key, raw_val in raw_usage.items():
            s_id = normalize_scheme_id(str(raw_key), allowed_schemes=allowed_set)
            if s_id != "none":
                usage[s_id] = _normalize_bool(raw_val, default=True)
                explicit_schemes.add(s_id)
    elif isinstance(raw_usage, list):
        for entry in raw_usage:
            if not isinstance(entry, dict):
                continue
            s_id = normalize_scheme_id(str(entry.get("scheme_id", "")), allowed_schemes=allowed_set)
            if s_id != "none" and "used_by_author" in entry:
                usage[s_id] = _normalize_bool(entry.get("used_by_author"), default=True)
                explicit_schemes.add(s_id)

    per_scheme_flags: dict[str, list[bool]] = {}
    for v in raw_verifs:
        if not isinstance(v, dict) or "used_by_author" not in v:
            continue
        q_key = str(v.get("question_id") or "").strip().lower()
        s_id = normalize_scheme_id(str(v.get("scheme_id", "")), allowed_schemes=allowed_set)
        if s_id == "none":
            s_id = _QUESTION_TO_SCHEME.get(q_key, "none")
        if s_id in allowed_set and s_id not in explicit_schemes:
            per_scheme_flags.setdefault(s_id, []).append(
                _normalize_bool(v.get("used_by_author"), default=True)
            )
    for s_id, flags in per_scheme_flags.items():
        usage[s_id] = any(flags)

    return usage


def run_vbc_step2(
    item: dict,
    scheme_ids: list[str] | str,
    llm: LLMClient,
    allow_abstention: bool | None = None,
) -> list[dict]:
    """VBC Step 2: Check scheme applicability and critical verification questions in one joint call."""
    raw_ids = [scheme_ids] if isinstance(scheme_ids, str) else list(scheme_ids)
    valid_schemes = list(dict.fromkeys(s_id for s_id in raw_ids if s_id in SCHEME_QUESTIONS))
    if not valid_schemes:
        return []

    has_context = bool(str(item.get("context") or "").strip())
    abstention_mode = (not has_context) if allow_abstention is None else allow_abstention

    scheme_blocks: list[str] = []
    for s_id in valid_schemes:
        desc = SCHEME_DESCRIPTIONS.get(s_id, "")
        q_lines = "\n".join(f'  - {q_id}: "{q_text}"' for q_id, q_text in SCHEME_QUESTIONS[s_id])
        scheme_blocks.append(f'Scheme "{s_id}" ({desc}):\n{q_lines}')
    questions_block = "\n\n".join(scheme_blocks)
    usage_schema = ", ".join(f'"{s}": true|false' for s in valid_schemes)

    if abstention_mode:
        task_b_block = (
            "Task B - Critical Questions (for EACH question, judge strictly against the Argument alone; "
            "external context is absent):\n"
            '- "Satisfied": The Argument itself supplies concrete, self-contained evidence confirming the '
            "critical requirement holds (do NOT mark Satisfied merely because the author's opinion sounds reasonable).\n"
            '- "Violated": The Argument itself explicitly contradicts or self-violates the critical requirement '
            "on its face (do NOT mark Violated merely because external supporting context is absent).\n"
            '- "Not Mentioned": Resolving the critical requirement depends on external background facts not '
            "provided in the Argument (such as unstated credentials, sample details, mechanisms, resource limits, "
            "or comparative evidence).\n\n"
        )
    else:
        task_b_block = (
            "Task B - Critical Questions (for EACH question, judge strictly against Argument and Context):\n"
            '- "Satisfied": Concrete evidence in the Argument or Context confirms the critical requirement holds '
            "(do NOT mark Satisfied merely because the author's opinion sounds reasonable or empathetic).\n"
            '- "Violated": Either (a) the Argument or Context contradicts the requirement, OR (b) the author '
            "asserts a claim using this scheme without concrete substantiating warrant in the Argument or Context.\n"
            '- "Not Mentioned": Avoid when context is provided; use only if the criterion genuinely cannot be '
            "evaluated from the supplied text.\n\n"
        )

    system_prompt = (
        "You are a careful argument-and-context verifier. First determine whether the target "
        "Argument's author actually uses each candidate scheme, then verify each critical question "
        "strictly against concrete evidence. Respond strictly in JSON."
    )
    user_prompt = (
        f"[VBC STEP 2: SCHEME APPLICABILITY & CRITICAL QUESTION VERIFICATION]\n"
        f"Candidate Reasoning Schemes: {', '.join(valid_schemes)}\n\n"
        f"Task A - scheme_usage (for EACH candidate scheme):\n"
        f"- true: The target Argument's author actually relies on this reasoning pattern to support their own claim "
        f"(even when replying to someone else).\n"
        f"- false: ONLY if the target Argument's author does NOT use this scheme themselves (e.g., it appears "
        f"only in a quoted/replied-to comment they are criticizing, it does not appear in their argument, or a "
        f"word like 'natural' is purely idiomatic).\n\n"
        f"{task_b_block}"
        f"Verification Questions:\n{questions_block}\n\n"
        f"{_format_input(item)}\n\n"
        f'Return JSON: {{"scheme_usage": {{{usage_schema}}}, '
        f'"verifications": [{{"scheme_id": "<scheme_id>", "question_id": "<q_id>", '
        f'"state": "Satisfied|Violated|Not Mentioned", "evidence": "<brief quote or reason>"}}]}}'
    )

    resp = llm.complete_json(system_prompt, user_prompt)
    raw_verifs = resp.get("verifications", [])
    if not isinstance(raw_verifs, list):
        raw_verifs = []
    scheme_usage = _extract_scheme_usage(resp, raw_verifs, valid_schemes)
    by_id = {
        str(v.get("question_id") or "").strip().lower(): v
        for v in raw_verifs
        if isinstance(v, dict)
    }

    results: list[dict] = []
    for s_id in valid_schemes:
        used = scheme_usage.get(s_id, True)
        for q_id, q_text in SCHEME_QUESTIONS[s_id]:
            matched = by_id.get(q_id.lower(), {})
            results.append(
                {
                    "scheme_id": s_id,
                    "used_by_author": used,
                    "question_id": q_id,
                    "question_text": q_text,
                    "state": normalize_verification_state(matched.get("state", "Not Mentioned")),
                    "evidence": str(matched.get("evidence") or ""),
                }
            )
    return results


def classify_vbc(
    item: dict,
    llm: LLMClient,
    candidate_classes: tuple[str, ...] = FALLACY_CLASSES,
    allow_abstention: bool | None = None,
) -> dict:
    """Proposed 3-Step Verify-Before-Classify (VBC) pipeline."""
    step1 = run_vbc_step1(item, llm, candidate_classes=candidate_classes)
    p1 = step1["primary_scheme"]
    p2 = step1["secondary_scheme"]
    candidate_schemes = step1["candidate_schemes"]
    stance = step1["author_stance"]

    has_context = bool(str(item.get("context") or "").strip())
    effective_allow_abstention = (not has_context) if allow_abstention is None else allow_abstention
    verifications = (
        run_vbc_step2(item, candidate_schemes, llm, allow_abstention=effective_allow_abstention)
        if candidate_schemes
        else []
    )
    fine_label, triggered_scheme, violated_q = decide_from_verifications(
        candidate_schemes,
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
        and violated_entry is not None
        and violated_entry.get("state") != "Violated"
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
            explanation = "Candidate schemes not asserted by target author (no fallacy scheme applied)."
        elif stance == "rebutting_or_quoting":
            explanation = (
                f"Scheme '{detected_scheme}' verified as Valid "
                f"(author stance: rebutting_or_quoting; no asserted violation)."
            )
        else:
            explanation = f"Scheme '{detected_scheme}' verified: critical warrant satisfied."
    else:
        explanation = (
            f"Scheme '{detected_scheme}' detected, but context does not mention required verification facts."
        )

    return {
        "instance_id": item["id"],
        "model_name": "VBC",
        "predicted_fine_label": fine_label,
        "predicted_label": to_coarse_label(fine_label),
        "detected_scheme": detected_scheme,
        "primary_scheme": p1,
        "secondary_scheme": p2,
        "author_stance": stance,
        "verifications": verifications,
        "violated_question_id": violated_q,
        "warrant_fallback_triggered": warrant_fallback_triggered,
        "explanation": explanation,
    }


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
    stance = step1["author_stance"]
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
            "author_stance": stance,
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
        "You are an expert in informal logic. Given the argument, its context, the detected "
        "reasoning schemes, and author stance, classify the argument. Respond strictly in JSON."
    )
    user_prompt = (
        f"[VBC ABLATED STEP 3: DIRECT CLASSIFICATION FROM SCHEME]\n"
        f"Detected Reasoning Schemes:\n{schemes_summary}\n"
        f"Author Stance: {stance}\n"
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
        "author_stance": stance,
        "verifications": [],
        "violated_question_id": None,
        "explanation": str(resp.get("explanation") or ""),
    }
