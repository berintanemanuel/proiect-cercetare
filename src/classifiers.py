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

    p1 = schemes[0]
    p2 = schemes[1] if len(schemes) > 1 else None

    by_scheme: dict[str, list[dict]] = {}
    for v in verifications:
        q_key = str(v.get("question_id") or "").strip().lower()
        s_id = v.get("scheme_id") or _QUESTION_TO_SCHEME.get(q_key)
        if s_id:
            by_scheme.setdefault(s_id, []).append(v)

    v_p1 = by_scheme.get(p1, [])
    v_p2 = by_scheme.get(p2, []) if p2 else []

    for scheme, v_list in ((p1, v_p1), (p2, v_p2)):
        if not scheme:
            continue
        for v in v_list:
            if v.get("state") == "Violated":
                return SCHEME_TO_FALLACY[scheme], scheme, v.get("question_id")

    if (
        v_p1
        and all(v.get("state") == "Satisfied" for v in v_p1)
        and (not v_p2 or all(v.get("state") == "Satisfied" for v in v_p2))
    ):
        return "Valid", p1, None

    if not allow_abstention and v_p1:
        primary_q_id = SCHEME_QUESTIONS[p1][0][0].lower()
        primary_v = next(
            (v for v in v_p1 if str(v.get("question_id") or "").strip().lower() == primary_q_id),
            v_p1[0],
        )
        if primary_v.get("state") == "Satisfied":
            return "Valid", p1, None
        return SCHEME_TO_FALLACY[p1], p1, primary_v.get("question_id")

    return "Not Enough Context", p1, None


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
        f"Do NOT select a pattern that only appears in a quoted or replied-to comment unless the target Argument's author also uses it:\n"
        f"{schemes_list}\n\n"
        f"Also classify author_stance as one of:\n"
        f'- "asserting": The author is making, endorsing, or defending an argument or claim themselves (including when replying to another comment using their own reasoning).\n'
        f'- "rebutting_or_quoting": The author is primarily quoting, questioning, summarizing, or refuting '
        f"someone else's claim.\n\n"
        f"{_format_input(item)}\n\n"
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


def run_vbc_step2(item: dict, scheme_ids: list[str] | str, llm: LLMClient) -> list[dict]:
    """VBC Step 2: Check candidate schemes' critical verification questions in one joint call."""
    raw_ids = [scheme_ids] if isinstance(scheme_ids, str) else list(scheme_ids)
    valid_schemes = list(dict.fromkeys(s_id for s_id in raw_ids if s_id in SCHEME_QUESTIONS))
    if not valid_schemes:
        return []

    scheme_blocks: list[str] = []
    for s_id in valid_schemes:
        desc = SCHEME_DESCRIPTIONS.get(s_id, "")
        q_lines = "\n".join(f'  - {q_id}: "{q_text}"' for q_id, q_text in SCHEME_QUESTIONS[s_id])
        scheme_blocks.append(f'Scheme "{s_id}" ({desc}):\n{q_lines}')
    questions_block = "\n\n".join(scheme_blocks)

    system_prompt = (
        "You are a careful argument-and-context verifier. Evaluate each critical question "
        "strictly for claims asserted by the target Argument's author (not a quoted or replied-to commenter in Context). "
        "Respond strictly in JSON."
    )
    user_prompt = (
        f"[VBC STEP 2: CRITICAL QUESTION VERIFICATION]\n"
        f"Candidate Reasoning Schemes: {', '.join(valid_schemes)}\n"
        f"Evaluate each verification question below ONLY for reasoning committed by the target Argument's author "
        f"(ignore claims made by a parent/quoted commenter in Context unless the target Argument's author adopts them) "
        f"using ONLY these three states:\n"
        f'- "Satisfied": Concrete evidence in the Context confirms the requirement holds, OR the target Argument\'s author '
        f"does not actually assert an unwarranted inference under this scheme (e.g., the scheme only appears in a "
        f"quoted/replied-to comment they are criticizing, does not apply to their own claim, or they are making a valid observation).\n"
        f'- "Violated": The target Argument\'s author themselves (not a quoted or replied-to commenter) asserts a conclusion '
        f"using this reasoning scheme AND either (a) the Context contradicts the requirement, OR (b) the Context provides no "
        f"substantiating warrant for the author's inferential leap.\n"
        f'- "Not Mentioned": Use ONLY when no external context is provided ("[No additional context provided]").\n\n'
        f"Verification Questions:\n{questions_block}\n\n"
        f"{_format_input(item)}\n\n"
        f'Return JSON: {{"verifications": [{{"scheme_id": "<scheme_id>", "question_id": "<q_id>", '
        f'"state": "Satisfied|Violated|Not Mentioned", "evidence": "<brief quote or reason>"}}]}}'
    )

    resp = llm.complete_json(system_prompt, user_prompt)
    raw_verifs = resp.get("verifications", [])
    if not isinstance(raw_verifs, list):
        raw_verifs = []
    by_id = {
        str(v.get("question_id") or "").strip().lower(): v
        for v in raw_verifs
        if isinstance(v, dict)
    }

    results: list[dict] = []
    for s_id in valid_schemes:
        for q_id, q_text in SCHEME_QUESTIONS[s_id]:
            matched = by_id.get(q_id.lower(), {})
            results.append(
                {
                    "scheme_id": s_id,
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
) -> dict:
    """Proposed 3-Step Verify-Before-Classify (VBC) pipeline."""
    step1 = run_vbc_step1(item, llm, candidate_classes=candidate_classes)
    p1 = step1["primary_scheme"]
    p2 = step1["secondary_scheme"]
    candidate_schemes = step1["candidate_schemes"]
    stance = step1["author_stance"]

    has_context = bool(str(item.get("context") or "").strip())
    verifications = run_vbc_step2(item, candidate_schemes, llm) if candidate_schemes else []
    fine_label, triggered_scheme, violated_q = decide_from_verifications(
        candidate_schemes,
        verifications,
        allow_abstention=not has_context,
    )
    detected_scheme = triggered_scheme or (
        p1 if p1 != "none" else (candidate_schemes[0] if candidate_schemes else "none")
    )

    if violated_q:
        failed_ev = next((v["evidence"] for v in verifications if v["question_id"] == violated_q), "")
        explanation = f"Scheme '{detected_scheme}' violated {violated_q}: {failed_ev}"
    elif fine_label == "Valid":
        if not candidate_schemes:
            explanation = f"No valid scheme detected ({step1['rationale']})."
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
