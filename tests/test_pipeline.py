"""Unit tests for the VBC fallacy detection pipeline, datasets, and evaluation metrics."""

from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
import threading
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.classifiers import (
    classify_cot,
    classify_vbc,
    classify_vbc_ablated,
    classify_zero_shot,
    decide_from_verifications,
    run_vbc_step1,
    run_vbc_step2,
)
from src.evaluate import compute_css, compute_fpr, compute_macro_f1
from src.llm_client import LLMClient, extract_json_object
from src.taxonomy import (
    COCOLOFA_FALLACY_CLASSES,
    FALLACY_CLASSES,
    FALLACY_TO_SCHEME,
    SCHEME_QUESTIONS,
    SCHEME_TO_FALLACY,
    is_fallacy_label,
    normalize_fallacy_label,
    normalize_scheme_id,
    normalize_verification_state,
    to_coarse_label,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_taxonomy_bijection_and_normalizers():
    """Verify all 11 schemes map 1-to-1 to the 11 fallacy classes and have 2 questions each."""
    assert len(FALLACY_CLASSES) == 11
    assert len(COCOLOFA_FALLACY_CLASSES) == 8
    assert len(SCHEME_TO_FALLACY) == 11

    for scheme_id, fallacy in SCHEME_TO_FALLACY.items():
        assert FALLACY_TO_SCHEME[fallacy] == scheme_id
        questions = SCHEME_QUESTIONS[scheme_id]
        assert len(questions) == 2
        for q_id, q_text in questions:
            assert q_id.startswith("q_")
            assert q_text.endswith("?")

    assert normalize_fallacy_label("ad-hominem") == "Ad Hominem"
    assert normalize_fallacy_label("whataboutism / worse problems") == "Appeal to Worse Problems"
    assert normalize_fallacy_label("not enough context") == "Not Enough Context"
    assert to_coarse_label("Not Enough Context") == "Valid"
    assert is_fallacy_label("Slippery Slope") is True
    assert is_fallacy_label("Valid") is False
    assert normalize_scheme_id("authority_citation") == "authority_citation"
    assert normalize_verification_state("not mentioned") == "Not Mentioned"
    assert normalize_verification_state("Violated") == "Violated"
    assert normalize_verification_state("Satisfied") == "Satisfied"


def test_datasets_integrity_and_balance():
    """Verify context_triplets.json (462 items: original_v1 + blind_v2) and cocolofa_sample.json (200 items)."""
    triplets_path = PROJECT_ROOT / "data" / "context_triplets.json"
    cocolofa_path = PROJECT_ROOT / "data" / "cocolofa_sample.json"

    triplets = json.loads(triplets_path.read_text(encoding="utf-8"))
    assert len(triplets) == 462
    assert len({t["id"] for t in triplets}) == 462
    assert Counter(t["condition"] for t in triplets) == {
        "bare": 154,
        "supporting": 154,
        "undermining": 154,
    }
    assert Counter(t["split"] for t in triplets) == {
        "original_v1": 132,
        "blind_v2": 330,
    }

    undermining_counts = Counter(t["true_label"] for t in triplets if t["condition"] == "undermining")
    v1_und = Counter(
        t["true_label"] for t in triplets if t["condition"] == "undermining" and t["split"] == "original_v1"
    )
    v2_und = Counter(
        t["true_label"] for t in triplets if t["condition"] == "undermining" and t["split"] == "blind_v2"
    )
    for cls in FALLACY_CLASSES:
        assert undermining_counts[cls] == 14
        assert v1_und[cls] == 4
        assert v2_und[cls] == 10

    cocolofa = json.loads(cocolofa_path.read_text(encoding="utf-8"))
    assert len(cocolofa) == 200
    assert len({c["id"] for c in cocolofa}) == 200
    cocolofa_counts = Counter(c["true_label"] for c in cocolofa)
    for cls in COCOLOFA_FALLACY_CLASSES:
        assert cocolofa_counts[cls] == 18
    assert cocolofa_counts["Valid"] == 56

    cocolofa_full_path = PROJECT_ROOT / "data" / "cocolofa_full_test.json"
    cocolofa_full = json.loads(cocolofa_full_path.read_text(encoding="utf-8"))
    assert len(cocolofa_full) == 798
    assert len({c["id"] for c in cocolofa_full}) == 798
    full_counts = Counter(c["true_label"] for c in cocolofa_full)
    assert full_counts["Valid"] == 317
    assert sum(full_counts[cls] for cls in COCOLOFA_FALLACY_CLASSES) == 481

    sf_path = PROJECT_ROOT / "data" / "scheme_foils_cocolofa.json"
    sf_items = json.loads(sf_path.read_text(encoding="utf-8"))
    assert len(sf_items) == 655
    assert len({x["id"] for x in sf_items}) == 655
    assert all(x["true_label"] == "Valid" and x["allow_abstention"] is False for x in sf_items)
    sf_classes = Counter(x["matched_fallacy_class"] for x in sf_items)
    for cls in COCOLOFA_FALLACY_CLASSES:
        assert sf_classes[cls] >= 70

    cocolofa_dev_path = PROJECT_ROOT / "data" / "cocolofa_dev.json"
    cocolofa_dev = json.loads(cocolofa_dev_path.read_text(encoding="utf-8"))
    assert len(cocolofa_dev) == 1538
    dev_ids = {c["id"] for c in cocolofa_dev}
    test_ids = {c["id"] for c in cocolofa_full}
    assert len(dev_ids) == 1538
    assert dev_ids.isdisjoint(test_ids)
    dev_counts = Counter(c["true_label"] for c in cocolofa_dev)
    assert dev_counts["Valid"] == 611
    assert sum(dev_counts[cls] for cls in COCOLOFA_FALLACY_CLASSES) == 927

    cocolofa_dev_sample_path = PROJECT_ROOT / "data" / "cocolofa_dev_sample.json"
    cocolofa_dev_sample = json.loads(cocolofa_dev_sample_path.read_text(encoding="utf-8"))
    assert len(cocolofa_dev_sample) == 520
    dev_sample_ids = {c["id"] for c in cocolofa_dev_sample}
    assert len(dev_sample_ids) == 520
    assert dev_sample_ids.issubset(dev_ids)
    assert dev_sample_ids.isdisjoint(test_ids)
    dev_sample_counts = Counter(c["true_label"] for c in cocolofa_dev_sample)
    assert dev_sample_counts["Valid"] == 200
    for cls in COCOLOFA_FALLACY_CLASSES:
        assert dev_sample_counts[cls] == 40


def test_llm_client_cache_and_json_extraction(tmp_path: Path):
    """Verify markdown code-fence stripping and SQLite response caching."""
    raw = 'Here is the JSON:\n```json\n{"scheme_id": "causal_claim"}\n```'
    assert extract_json_object(raw) == {"scheme_id": "causal_claim"}

    calls = []

    def fake_transport(messages, model, temperature):
        calls.append(messages)
        return '```json\n{"predicted_label": "False Cause", "explanation": "Coincidence"}\n```'

    client = LLMClient(
        model="test-model",
        cache_path=str(tmp_path / "cache.db"),
        transport=fake_transport,
    )
    res1 = client.complete_json("sys", "prompt A")
    res2 = client.complete_json("sys", "prompt A")
    assert res1["predicted_label"] == "False Cause"
    assert res2 == res1
    assert len(calls) == 1


def test_vbc_decision_rule_and_classifiers(tmp_path: Path):
    """Verify Step 3 decision logic and VBC vs. Baseline behavior on a triplet."""
    # Violated takes precedence over Not Mentioned
    verifs = [
        {"question_id": "q_1_1", "state": "Not Mentioned", "evidence": ""},
        {"question_id": "q_1_2", "state": "Violated", "evidence": "Conflict of interest"},
    ]
    assert decide_from_verifications("authority_citation", verifs) == (
        "Appeal to Authority",
        "authority_citation",
        "q_1_2",
    )

    def mock_transport(messages, model, temperature):
        prompt = messages[-1]["content"]
        if "VBC STEP 1" in prompt:
            return (
                '{"primary_scheme": "authority_citation", '
                '"secondary_scheme": "popular_consensus", '
                '"author_stance": "asserting", '
                '"rationale": "Cites Dr. Meyer"}'
            )
        if "VBC STEP 2" in prompt:
            if "quantum chemist" in prompt:
                return '{"verifications": [{"scheme_id": "authority_citation", "question_id": "q_1_1", "state": "Violated", "evidence": "Quantum chemist, not virologist"}, {"scheme_id": "authority_citation", "question_id": "q_1_2", "state": "Violated", "evidence": "Contradicted by trials"}]}'
            if "clinical immunology" in prompt:
                return '{"verifications": [{"scheme_id": "authority_citation", "question_id": "q_1_1", "state": "Satisfied", "evidence": "Immunologist"}, {"scheme_id": "authority_citation", "question_id": "q_1_2", "state": "Satisfied", "evidence": "Replicated meta-analysis"}]}'
            return '{"verifications": [{"scheme_id": "authority_citation", "question_id": "q_1_1", "state": "Not Mentioned", "evidence": "No background"}, {"scheme_id": "authority_citation", "question_id": "q_1_2", "state": "Not Mentioned", "evidence": "No context"}]}'
        return '{"predicted_label": "Appeal to Authority", "reasoning": "Cites authority", "explanation": "Cites authority"}'

    llm = LLMClient(cache_path=str(tmp_path / "cache.db"), transport=mock_transport)
    bare = {"id": "t01_bare", "triplet_id": "t01", "condition": "bare", "argument": "Dr. Meyer says vitamin C cures viruses.", "context": "", "true_label": "Not Enough Context"}
    supp = {"id": "t01_supp", "triplet_id": "t01", "condition": "supporting", "argument": "Dr. Meyer says vitamin C cures viruses.", "context": "Specialized in clinical immunology.", "true_label": "Valid"}
    und = {"id": "t01_und", "triplet_id": "t01", "condition": "undermining", "argument": "Dr. Meyer says vitamin C cures viruses.", "context": "He is a quantum chemist.", "true_label": "Appeal to Authority"}

    assert classify_vbc(bare, llm)["predicted_fine_label"] == "Not Enough Context"
    assert classify_vbc(bare, llm)["predicted_label"] == "Valid"
    assert classify_vbc(supp, llm)["predicted_label"] == "Valid"
    assert classify_vbc(und, llm)["predicted_label"] == "Appeal to Authority"

    assert classify_zero_shot(bare, llm)["predicted_label"] == "Appeal to Authority"
    assert classify_cot(bare, llm)["predicted_label"] == "Appeal to Authority"
    assert classify_vbc_ablated(bare, llm)["predicted_label"] == "Appeal to Authority"


def test_evaluation_metrics_fpr_css_and_f1():
    """Verify FPR, Context Sensitivity Score (CSS), and Macro-F1 math."""
    items = [
        {"id": "1b", "triplet_id": "t1", "condition": "bare", "true_label": "Not Enough Context"},
        {"id": "1s", "triplet_id": "t1", "condition": "supporting", "true_label": "Valid"},
        {"id": "1u", "triplet_id": "t1", "condition": "undermining", "true_label": "Appeal to Authority"},
        {"id": "2b", "triplet_id": "t2", "condition": "bare", "true_label": "Not Enough Context"},
        {"id": "2s", "triplet_id": "t2", "condition": "supporting", "true_label": "Valid"},
        {"id": "2u", "triplet_id": "t2", "condition": "undermining", "true_label": "False Cause"},
    ]
    preds = [
        {"instance_id": "1b", "predicted_label": "Valid"},
        {"instance_id": "1s", "predicted_label": "Valid"},
        {"instance_id": "1u", "predicted_label": "Appeal to Authority"},
        {"instance_id": "2b", "predicted_label": "False Cause"},
        {"instance_id": "2s", "predicted_label": "Valid"},
        {"instance_id": "2u", "predicted_label": "False Cause"},
    ]

    assert compute_fpr(items, preds, condition="bare") == pytest.approx(0.5)
    assert compute_fpr(items, preds, condition="supporting") == pytest.approx(0.0)
    assert compute_fpr(items, preds) == pytest.approx(0.25)
    assert compute_css(items, preds) == pytest.approx(1.0)

    f1 = compute_macro_f1(
        items,
        preds,
        target_classes=("Appeal to Authority", "False Cause"),
        condition="undermining",
    )
    assert f1["macro_f1"] == pytest.approx(1.0)


def test_extract_json_strips_think_tags():
    """Verify <think>...</think> reasoning blocks with braces are ignored before JSON parsing."""
    raw = '<think>Maybe {"wrong": 1}?</think>\n{"predicted_label": "Valid", "explanation": "Ok"}'
    assert extract_json_object(raw) == {"predicted_label": "Valid", "explanation": "Ok"}


def test_extract_json_repairs_missing_opening_quote():
    """Verify small-LLM JSON missing an opening quote on a string value is recovered."""
    raw = (
        '{"predicted_label": "Appeal to Authority", '
        '"explanation": The argument relies on Dr. Petrescu without independent evidence."}'
    )
    assert extract_json_object(raw) == {
        "predicted_label": "Appeal to Authority",
        "explanation": "The argument relies on Dr. Petrescu without independent evidence.",
    }


def test_complete_json_retries_and_does_not_cache_invalid_json(tmp_path: Path):
    """Verify complete_json evicts unparseable output and caches only valid JSON after retry."""
    calls = []

    def flaky_transport(messages, model, temperature):
        calls.append(messages[-1]["content"])
        if len(calls) == 1:
            return "Sorry, I cannot output JSON right now."
        return '{"predicted_label": "Valid", "explanation": "Fixed"}'

    cache_file = tmp_path / "retry_cache.db"
    client = LLMClient(model="test-model", cache_path=str(cache_file), transport=flaky_transport)
    res1 = client.complete_json("sys", "prompt A")
    res2 = client.complete_json("sys", "prompt A")
    assert res1 == {"predicted_label": "Valid", "explanation": "Fixed"}
    assert res2 == res1
    assert len(calls) == 2


def test_lmstudio_endpoint_resolution_and_http_call(tmp_path: Path, monkeypatch):
    """Verify lmstudio/ prefix and local base_url resolution, plus real HTTP payload."""
    from src.llm_client import _resolve_endpoint_and_key

    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    url, key = _resolve_endpoint_and_key("lmstudio/qwen3.5-4b", None, None)
    assert url == "http://127.0.0.1:1234/v1/chat/completions"
    assert key

    url2, key2 = _resolve_endpoint_and_key("qwen3.5:4b", None, "http://127.0.0.1:1234")
    assert url2 == "http://127.0.0.1:1234/v1/chat/completions"
    assert key2

    url3, key3 = _resolve_endpoint_and_key("qwen3.5-4b", None, "http://127.0.0.1:1234/v1")
    assert url3 == "http://127.0.0.1:1234/v1/chat/completions"
    assert key3

    received = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            received["path"] = self.path
            received["body"] = json.loads(self.rfile.read(length).decode("utf-8"))
            resp = json.dumps({"choices": [{"message": {"content": '{"ok": true}'}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = LLMClient(
            model="lmstudio/qwen3.5-4b",
            base_url=f"http://127.0.0.1:{port}",
            cache_path=str(tmp_path / "cache.db"),
        )
        out = client.complete_json("sys", "user")
        assert out == {"ok": True}
        assert received["path"] == "/v1/chat/completions"
        assert received["body"]["model"] == "qwen3.5-4b"
    finally:
        server.shutdown()
        server.server_close()


def test_backup_existing_results_on_different_model(tmp_path: Path):
    """Verify existing results are backed up when starting a run with a different model."""
    from scripts.run_experiments import backup_existing_results

    results_dir = tmp_path / "results"
    backup_root = tmp_path / "results_backup"
    results_dir.mkdir()
    metrics_payload = {"model": "lmstudio/qwen3.5:4b", "triplets": {"ZeroShot": {}}}
    preds_payload = {"triplets": {"ZeroShot": []}}
    (results_dir / "experiment_metrics.json").write_text(json.dumps(metrics_payload), encoding="utf-8")
    (results_dir / "predictions.json").write_text(json.dumps(preds_payload), encoding="utf-8")

    backup_dir = backup_existing_results(results_dir, backup_root, current_model="gemini-3.5-flash-lite")
    assert backup_dir is not None
    assert backup_dir.parent == backup_root
    assert ":" not in backup_dir.name and "/" not in backup_dir.name
    assert json.loads((backup_dir / "experiment_metrics.json").read_text(encoding="utf-8")) == metrics_payload
    assert json.loads((backup_dir / "predictions.json").read_text(encoding="utf-8")) == preds_payload


def test_backup_existing_results_skips_same_model(tmp_path: Path):
    """Verify no backup is created when running with the same model as existing results."""
    from scripts.run_experiments import backup_existing_results

    results_dir = tmp_path / "results"
    backup_root = tmp_path / "results_backup"
    results_dir.mkdir()
    (results_dir / "experiment_metrics.json").write_text(
        json.dumps({"model": "gemini-3.5-flash-lite"}), encoding="utf-8"
    )

    assert backup_existing_results(results_dir, backup_root, current_model="gemini-3.5-flash-lite") is None
    assert not backup_root.exists()


def test_gemma_endpoint_resolution_and_cache_isolation(tmp_path: Path, monkeypatch):
    """Verify gemma-* models route to Gemini endpoint and do not reuse gemini-* fallback cache."""
    from src.llm_client import _resolve_endpoint_and_key

    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    url, key = _resolve_endpoint_and_key("gemma-4-31b-it", None, None)
    assert url == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    assert key == "test-gemini-key"

    cache_file = tmp_path / "shared_cache.db"
    gemini_client = LLMClient(model="gemini-3.5-flash-lite", cache_path=str(cache_file))
    gemini_client._save_cached_response(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "prompt"}],
        '{"predicted_label": "False Cause"}',
    )

    gemma_calls = []
    gemma_client = LLMClient(model="gemma-4-31b-it", cache_path=str(cache_file))
    gemma_client._invoke_model = lambda msgs: (
        gemma_calls.append(msgs) or '{"predicted_label": "Valid"}'
    )
    assert gemma_client.complete_json("sys", "prompt") == {"predicted_label": "Valid"}
    assert len(gemma_calls) == 1


def test_vbc_candidate_classes_filtering_and_no_abstention_with_context(tmp_path: Path):
    """Verify VBC filters schemes by candidate_classes and forbids Not Enough Context when context is present."""
    seen_prompts = []

    def mock_transport(messages, model, temperature):
        prompt = messages[-1]["content"]
        seen_prompts.append(prompt)
        if "VBC STEP 1" in prompt:
            return (
                '{"primary_scheme": "naturalness_appeal", '
                '"secondary_scheme": "tradition_appeal", '
                '"author_stance": "asserting", '
                '"rationale": "Appeals to nature"}'
            )
        if "VBC STEP 2" in prompt:
            return '{"verifications": [{"scheme_id": "naturalness_appeal", "question_id": "q_9_1", "state": "Not Mentioned", "evidence": "No warrant provided"}, {"scheme_id": "naturalness_appeal", "question_id": "q_9_2", "state": "Satisfied", "evidence": "Ok"}]}'
        return '{"predicted_label": "Valid"}'

    llm = LLMClient(cache_path=str(tmp_path / "cache.db"), transport=mock_transport)
    cocolofa_item = {
        "id": "cocolofa_1",
        "condition": "benchmark",
        "argument": "Censorship is unnatural, so it is always wrong.",
        "context": "News Article: Debate over internet regulations.",
        "true_label": "Appeal to Nature",
    }
    res = classify_vbc(cocolofa_item, llm, candidate_classes=COCOLOFA_FALLACY_CLASSES)
    assert "analogical_comparison" not in seen_prompts[0]
    assert "causal_claim" not in seen_prompts[0]
    assert "speaker_critique" not in seen_prompts[0]
    assert res["predicted_fine_label"] == "Appeal to Nature"
    assert res["predicted_label"] == "Appeal to Nature"
    assert res["violated_question_id"] == "q_9_1"


def test_strict_model_disables_cross_model_cache_and_fallback(tmp_path: Path, monkeypatch):
    """Verify strict_model=True only hits the requested model's cache and refuses fallback rotation."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    cache_file = tmp_path / "strict_cache.db"

    fallback_client = LLMClient(model="gemini-3.1-flash-lite", cache_path=str(cache_file))
    fallback_client._save_cached_response(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "prompt"}],
        '{"predicted_label": "False Cause"}',
    )

    # Default non-strict mode reads fallback cache entry
    non_strict = LLMClient(model="gemini-3.5-flash-lite", cache_path=str(cache_file))
    assert non_strict.complete_json("sys", "prompt") == {"predicted_label": "False Cause"}

    # Strict mode ignores 3.1 cache entry, invokes 3.5 directly, and blocks fallback switching
    calls = []
    strict = LLMClient(
        model="gemini-3.5-flash-lite",
        cache_path=str(cache_file),
        strict_model=True,
    )
    strict._invoke_model = lambda msgs: (
        calls.append(msgs) or '{"predicted_label": "Valid"}'
    )
    assert strict.complete_json("sys", "prompt") == {"predicted_label": "Valid"}
    assert len(calls) == 1
    assert strict._switch_to_next_gemini_model("daily quota reached") is False
    assert strict.model == "gemini-3.5-flash-lite"


def test_vbc_step1_top2_routing_stance_and_deduplication(tmp_path: Path):
    """Verify Step 1 removes 'none', filters schemes, deduplicates p2, and normalizes stance."""
    seen_prompts = []

    def mock_transport(messages, model, temperature):
        prompt = messages[-1]["content"]
        seen_prompts.append(prompt)
        if "dup_test" in prompt:
            return (
                '{"primary_scheme": "sample_generalization", '
                '"secondary_scheme": "sample_generalization", '
                '"author_stance": "Quoting another commenter", '
                '"rationale": "Quotes a hasty generalization."}'
            )
        if "invalid_stance" in prompt:
            return (
                '{"primary_scheme": "causal_claim", '
                '"secondary_scheme": "naturalness_appeal", '
                '"author_stance": null, '
                '"rationale": "Blends causal and nature cues."}'
            )
        return (
            '{"primary_scheme": "sample_generalization", '
            '"secondary_scheme": "consequence_chain", '
            '"author_stance": "asserting", '
            '"rationale": "Anecdote plus slippery slope."}'
        )

    llm = LLMClient(cache_path=str(tmp_path / "cache.db"), transport=mock_transport)

    # 1. Filtered classes (CoCoLoFa 8-class) excludes causal_claim and 'none'
    item_filtered = {"id": "c1", "argument": "One bad app means all bans lead to tyranny.", "context": "News."}
    res_filtered = run_vbc_step1(item_filtered, llm, candidate_classes=COCOLOFA_FALLACY_CLASSES)
    assert '"none"' not in seen_prompts[0].lower()
    assert "causal_claim" not in seen_prompts[0]
    assert "target argument's author" in seen_prompts[0].lower()
    assert res_filtered == {
        "primary_scheme": "sample_generalization",
        "secondary_scheme": "consequence_chain",
        "candidate_schemes": ["sample_generalization", "consequence_chain"],
        "author_stance": "asserting",
        "rationale": "Anecdote plus slippery slope.",
    }

    # 2. Duplicate p2 == p1 collapses secondary_scheme to 'none', plus quoting stance normalization
    item_dup = {"id": "c2", "argument": "dup_test argument", "context": "Reply context."}
    res_dup = run_vbc_step1(item_dup, llm, candidate_classes=COCOLOFA_FALLACY_CLASSES)
    assert res_dup["primary_scheme"] == "sample_generalization"
    assert res_dup["secondary_scheme"] == "none"
    assert res_dup["candidate_schemes"] == ["sample_generalization"]
    assert res_dup["author_stance"] == "rebutting_or_quoting"

    # 3. Excluded scheme hallucinated in p1 under COCOLOFA_FALLACY_CLASSES + null stance -> asserting
    item_excl = {"id": "c3", "argument": "invalid_stance argument", "context": "Context."}
    res_excl = run_vbc_step1(item_excl, llm, candidate_classes=COCOLOFA_FALLACY_CLASSES)
    assert res_excl["primary_scheme"] == "none"
    assert res_excl["secondary_scheme"] == "naturalness_appeal"
    assert res_excl["candidate_schemes"] == ["naturalness_appeal"]
    assert res_excl["author_stance"] == "asserting"

    # 4. Refuting/questioning stance strings normalize to rebutting_or_quoting, and null rationale -> ""
    def stance_transport(messages, model, temperature):
        prompt = messages[-1]["content"]
        if "question_case" in prompt:
            return '{"primary_scheme": "popular_consensus", "secondary_scheme": "false_dilemma", "author_stance": "Questioning parent claim", "rationale": null}'
        return '{"primary_scheme": "popular_consensus", "secondary_scheme": "disjunctive_framing", "author_stance": "Refuting opponent", "rationale": "Refutes."}'

    stance_llm = LLMClient(cache_path=str(tmp_path / "stance_cache.db"), transport=stance_transport)
    res_ref = run_vbc_step1({"id": "c4", "argument": "refute_case", "context": "Ctx"}, stance_llm, candidate_classes=COCOLOFA_FALLACY_CLASSES)
    assert res_ref["author_stance"] == "rebutting_or_quoting"
    res_q = run_vbc_step1({"id": "c5", "argument": "question_case", "context": "Ctx"}, stance_llm, candidate_classes=COCOLOFA_FALLACY_CLASSES)
    assert res_q["author_stance"] == "rebutting_or_quoting"
    assert res_q["rationale"] == ""


def test_vbc_step2_joint_verification_and_alignment(tmp_path: Path):
    """Verify Step 2 parses scheme_usage separately from strict evidence verification and aligns output."""
    calls = []

    def mock_transport(messages, model, temperature):
        prompt = messages[-1]["content"]
        calls.append(prompt)
        if "omitted_usage" in prompt:
            return json.dumps(
                {
                    "verifications": [
                        {"question_id": "q_5_1", "state": "Violated", "evidence": None},
                        {"question_id": "q_4_2", "state": "Satisfied", "evidence": "Multiple sources cited"},
                        {"question_id": " Q_4_1 ", "state": "Satisfied", "evidence": "Survey data given"},
                    ]
                }
            )
        return json.dumps(
            {
                "scheme_usage": {
                    "sample_generalization": False,
                    "consequence_chain": True,
                },
                "verifications": [
                    {"question_id": "q_5_1", "state": "Violated", "evidence": None},
                    {"question_id": "q_4_2", "state": "Satisfied", "evidence": "Multiple sources cited"},
                    {"question_id": " Q_4_1 ", "state": "Satisfied", "evidence": "Survey data given"},
                ],
            }
        )

    llm = LLMClient(cache_path=str(tmp_path / "cache.db"), transport=mock_transport)
    item = {"id": "x1", "argument": "Arg", "context": "Ctx"}

    # Empty / 'none' schemes make zero LLM calls
    assert run_vbc_step2(item, [], llm) == []
    assert run_vbc_step2(item, ["none"], llm) == []
    assert len(calls) == 0

    # Joint 2-scheme verification makes 1 LLM call, attaches used_by_author, and avoids the old loophole wording
    res = run_vbc_step2(item, ["sample_generalization", "consequence_chain"], llm)
    assert len(calls) == 1
    assert "sample_generalization" in calls[0]
    assert "consequence_chain" in calls[0]
    assert "target argument's author" in calls[0].lower()
    assert "valid observation" not in calls[0].lower()
    assert "scheme_usage" in calls[0]
    assert [v["question_id"] for v in res] == ["q_4_1", "q_4_2", "q_5_1", "q_5_2"]
    assert [v["scheme_id"] for v in res] == [
        "sample_generalization",
        "sample_generalization",
        "consequence_chain",
        "consequence_chain",
    ]
    assert [v["used_by_author"] for v in res] == [False, False, True, True]
    assert res[0]["state"] == "Satisfied"
    assert res[2]["state"] == "Violated"
    assert res[2]["evidence"] == ""
    assert res[3]["state"] == "Not Mentioned"
    assert res[3]["evidence"] == ""

    # Missing scheme_usage defaults used_by_author to True for safety
    res_omitted = run_vbc_step2(
        {"id": "x2", "argument": "omitted_usage Arg", "context": "Ctx"},
        ["sample_generalization", "consequence_chain"],
        llm,
    )
    assert all(v["used_by_author"] is True for v in res_omitted)


def test_decide_from_verifications_v2_priority_and_edges():
    """Verify used_by_author filtering, p1->p2 violation priority, untagged lookup, deduplication, and empty guards."""
    # 1. p1 takes precedence when both p1 and p2 are Violated (also without scheme_id tags)
    both_violated_untagged = [
        {"question_id": "q_5_1", "state": "Violated", "evidence": "Speculative"},
        {"question_id": "q_4_1", "state": "Violated", "evidence": "Too small sample"},
        {"question_id": "q_4_2", "state": "Satisfied", "evidence": "Ok"},
        {"question_id": "q_5_2", "state": "Satisfied", "evidence": "Ok"},
    ]
    assert decide_from_verifications(
        ["sample_generalization", "consequence_chain"],
        both_violated_untagged,
        allow_abstention=False,
    ) == ("Hasty Generalization", "sample_generalization", "q_4_1")

    # 2. If p1 is NOT used_by_author (even if marked Violated) and p2 IS used_by_author and Violated -> triggers p2
    p1_unused_p2_violated = [
        {"scheme_id": "sample_generalization", "used_by_author": False, "question_id": "q_4_1", "state": "Violated", "evidence": "Quoted from opponent"},
        {"scheme_id": "sample_generalization", "used_by_author": False, "question_id": "q_4_2", "state": "Violated", "evidence": "Quoted"},
        {"scheme_id": "consequence_chain", "used_by_author": True, "question_id": "q_5_1", "state": "Violated", "evidence": "Author's own speculative leap"},
        {"scheme_id": "consequence_chain", "used_by_author": True, "question_id": "q_5_2", "state": "Satisfied", "evidence": "Ok"},
    ]
    assert decide_from_verifications(
        ["sample_generalization", "consequence_chain"],
        p1_unused_p2_violated,
        allow_abstention=False,
    ) == ("Slippery Slope", "consequence_chain", "q_5_1")

    # 3. If ALL candidate schemes have used_by_author == False -> ("Valid", None, None) even if states are Violated
    none_used = [
        {"scheme_id": "sample_generalization", "used_by_author": False, "question_id": "q_4_1", "state": "Violated", "evidence": ""},
        {"scheme_id": "sample_generalization", "used_by_author": False, "question_id": "q_4_2", "state": "Not Mentioned", "evidence": ""},
    ]
    assert decide_from_verifications(
        ["sample_generalization"],
        none_used,
        allow_abstention=False,
    ) == ("Valid", None, None)

    # 4. p1 Satisfied + p2 Violated (untagged verifications) -> triggers p2 fallacy and question_id
    p1_ok_p2_bad = [
        {"question_id": "q_4_1", "state": "Satisfied", "evidence": "Ok"},
        {"question_id": "q_4_2", "state": "Satisfied", "evidence": "Ok"},
        {"question_id": "q_5_1", "state": "Violated", "evidence": "Speculative"},
        {"question_id": "q_5_2", "state": "Satisfied", "evidence": "Ok"},
    ]
    assert decide_from_verifications(
        ["sample_generalization", "consequence_chain"],
        p1_ok_p2_bad,
        allow_abstention=False,
    ) == ("Slippery Slope", "consequence_chain", "q_5_1")

    # 5. All Satisfied across p1 and p2 -> ("Valid", p1, None), even with duplicate candidate_schemes
    all_ok = [
        {"scheme_id": "sample_generalization", "question_id": "q_4_1", "state": "Satisfied", "evidence": "Ok"},
        {"scheme_id": "sample_generalization", "question_id": "q_4_2", "state": "Satisfied", "evidence": "Ok"},
    ]
    assert decide_from_verifications(
        ["sample_generalization", "sample_generalization"],
        all_ok,
        allow_abstention=True,
    ) == ("Valid", "sample_generalization", None)

    # 6. Context-present warrant rule: V_{p1}[0] == Satisfied -> ("Valid", p1, None) even with Not Mentioned in p2
    p1_warrant_ok = [
        {"scheme_id": "authority_citation", "question_id": "q_1_1", "state": "Satisfied", "evidence": "Verified expert"},
        {"scheme_id": "authority_citation", "question_id": "q_1_2", "state": "Not Mentioned", "evidence": ""},
        {"scheme_id": "causal_claim", "question_id": "q_6_1", "state": "Not Mentioned", "evidence": ""},
        {"scheme_id": "causal_claim", "question_id": "q_6_2", "state": "Not Mentioned", "evidence": ""},
    ]
    assert decide_from_verifications(
        ["authority_citation", "causal_claim"],
        p1_warrant_ok,
        allow_abstention=False,
    ) == ("Valid", "authority_citation", None)

    # 7. Out-of-order verifications with q_1_1 Not Mentioned still resolves primary warrant q_1_1
    p1_warrant_missing_out_of_order = [
        {"scheme_id": "authority_citation", "question_id": "q_1_2", "state": "Satisfied", "evidence": ""},
        {"scheme_id": "authority_citation", "question_id": "q_1_1", "state": "Not Mentioned", "evidence": ""},
    ]
    assert decide_from_verifications(
        ["authority_citation"],
        p1_warrant_missing_out_of_order,
        allow_abstention=False,
    ) == ("Appeal to Authority", "authority_citation", "q_1_1")

    # 8. Bare-claim abstention when not all questions are Satisfied
    p1_ok_p2_unmentioned = [
        {"scheme_id": "authority_citation", "question_id": "q_1_1", "state": "Satisfied", "evidence": ""},
        {"scheme_id": "authority_citation", "question_id": "q_1_2", "state": "Satisfied", "evidence": ""},
        {"scheme_id": "causal_claim", "question_id": "q_6_1", "state": "Not Mentioned", "evidence": ""},
        {"scheme_id": "causal_claim", "question_id": "q_6_2", "state": "Not Mentioned", "evidence": ""},
    ]
    assert decide_from_verifications(
        ["authority_citation", "causal_claim"],
        p1_ok_p2_unmentioned,
        allow_abstention=True,
    ) == ("Not Enough Context", "authority_citation", None)

    # 9. Empty candidate_schemes / empty verifications guard (no IndexError)
    assert decide_from_verifications([], [], allow_abstention=False) == ("Valid", None, None)
    assert decide_from_verifications(["none"], [], allow_abstention=False) == ("Valid", None, None)
    assert decide_from_verifications(["authority_citation"], [], allow_abstention=False) == (
        "Not Enough Context",
        "authority_citation",
        None,
    )


def test_classify_vbc_v2_collision_stance_and_ablated(tmp_path: Path):
    """Verify VBC v2 resolves 2-scheme collisions in <=2 calls, verifies rebuttals via Step 2, and handles edge cases."""
    call_log = []

    def mock_transport(messages, model, temperature):
        prompt = messages[-1]["content"]
        call_log.append(prompt)
        if "VBC STEP 1" in prompt:
            if "pure_rebuttal_case" in prompt:
                return (
                    '{"primary_scheme": "sample_generalization", '
                    '"secondary_scheme": "consequence_chain", '
                    '"author_stance": "rebutting_or_quoting", '
                    '"rationale": "Speaker critiques parent commenter\'s claim."}'
                )
            if "fallacious_rebuttal_case" in prompt:
                return (
                    '{"primary_scheme": "consequence_chain", '
                    '"secondary_scheme": "popular_consensus", '
                    '"author_stance": "rebutting_or_quoting", '
                    '"rationale": "Rebuts parent but also invokes majority consensus."}'
                )
            if "unknown_schemes_case" in prompt:
                return (
                    '{"primary_scheme": "bogus_scheme", '
                    '"secondary_scheme": "another_bogus", '
                    '"author_stance": "asserting", '
                    '"rationale": "Garbled scheme names."}'
                )
            return (
                '{"primary_scheme": "sample_generalization", '
                '"secondary_scheme": "consequence_chain", '
                '"author_stance": "asserting", '
                '"rationale": "Blends sample and slope."}'
            )
        if "VBC STEP 2" in prompt:
            if "pure_rebuttal_case" in prompt:
                return json.dumps(
                    {
                        "scheme_usage": {
                            "sample_generalization": False,
                            "consequence_chain": False,
                        },
                        "verifications": [
                            {"scheme_id": "sample_generalization", "question_id": "q_4_1", "state": "Violated", "evidence": "Opponent used small sample"},
                            {"scheme_id": "sample_generalization", "question_id": "q_4_2", "state": "Violated", "evidence": "Opponent cherry-picked"},
                            {"scheme_id": "consequence_chain", "question_id": "q_5_1", "state": "Violated", "evidence": "Opponent slope"},
                            {"scheme_id": "consequence_chain", "question_id": "q_5_2", "state": "Satisfied", "evidence": "Ok"},
                        ],
                    }
                )
            if "fallacious_rebuttal_case" in prompt:
                return json.dumps(
                    {
                        "scheme_usage": {
                            "consequence_chain": False,
                            "popular_consensus": True,
                        },
                        "verifications": [
                            {"scheme_id": "consequence_chain", "question_id": "q_5_1", "state": "Violated", "evidence": "Parent slope"},
                            {"scheme_id": "consequence_chain", "question_id": "q_5_2", "state": "Satisfied", "evidence": "Ok"},
                            {"scheme_id": "popular_consensus", "question_id": "q_2_1", "state": "Violated", "evidence": "Author claims most people agree without factual evidence"},
                            {"scheme_id": "popular_consensus", "question_id": "q_2_2", "state": "Violated", "evidence": "Bandwagon assertion"},
                        ],
                    }
                )
            return json.dumps(
                {
                    "scheme_usage": {
                        "sample_generalization": True,
                        "consequence_chain": True,
                    },
                    "verifications": [
                        {"scheme_id": "sample_generalization", "question_id": "q_4_1", "state": "Satisfied", "evidence": "Sample confirmed"},
                        {"scheme_id": "sample_generalization", "question_id": "q_4_2", "state": "Satisfied", "evidence": "No cherry-picking"},
                        {"scheme_id": "consequence_chain", "question_id": "q_5_1", "state": "Violated", "evidence": "No causal link for chain"},
                        {"scheme_id": "consequence_chain", "question_id": "q_5_2", "state": "Satisfied", "evidence": "Ok"},
                    ],
                }
            )
        return '{"predicted_label": "Slippery Slope", "explanation": "Speculative chain."}'

    llm = LLMClient(cache_path=str(tmp_path / "cache.db"), transport=mock_transport)

    # 1. Secondary scheme collision resolved in 2 LLM calls
    collision_item = {
        "id": "col_1",
        "argument": "Three stores closed, so soon the whole city economy will collapse.",
        "context": "Three stores closed due to lease expiration; city GDP grew 3%.",
    }
    res_col = classify_vbc(collision_item, llm, candidate_classes=COCOLOFA_FALLACY_CLASSES)
    assert len(call_log) == 2
    assert res_col["primary_scheme"] == "sample_generalization"
    assert res_col["secondary_scheme"] == "consequence_chain"
    assert res_col["author_stance"] == "asserting"
    assert res_col["detected_scheme"] == "consequence_chain"
    assert res_col["violated_question_id"] == "q_5_1"
    assert res_col["predicted_fine_label"] == "Slippery Slope"
    assert res_col["predicted_label"] == "Slippery Slope"

    # 2. Pure rebuttal goes through Step 2 (2 calls) and returns Valid with detected_scheme='none' when neither scheme is used by author
    call_log.clear()
    rebut_item = {
        "id": "reb_1",
        "argument": "pure_rebuttal_case: You claim one store closing collapses the economy, which makes no sense.",
        "context": "Reply thread.",
    }
    res_reb = classify_vbc(rebut_item, llm, candidate_classes=COCOLOFA_FALLACY_CLASSES)
    assert len(call_log) == 2
    assert res_reb["author_stance"] == "rebutting_or_quoting"
    assert res_reb["predicted_fine_label"] == "Valid"
    assert res_reb["predicted_label"] == "Valid"
    assert res_reb["violated_question_id"] is None
    assert res_reb["detected_scheme"] == "none"

    # 3. Fallacious rebuttal is NOT blindly marked Valid; Step 2 skips parent's scheme and catches author's own Appeal to Majority
    call_log.clear()
    fallacious_rebut_item = {
        "id": "reb_2",
        "argument": "fallacious_rebuttal_case: Your slippery slope is wrong, and most people agree with me.",
        "context": "Reply thread.",
    }
    res_freb = classify_vbc(fallacious_rebut_item, llm, candidate_classes=COCOLOFA_FALLACY_CLASSES)
    assert len(call_log) == 2
    assert res_freb["author_stance"] == "rebutting_or_quoting"
    assert res_freb["predicted_fine_label"] == "Appeal to Majority"
    assert res_freb["predicted_label"] == "Appeal to Majority"
    assert res_freb["detected_scheme"] == "popular_consensus"
    assert res_freb["violated_question_id"] == "q_2_1"

    # 4. Unrecognized Step 1 schemes do not crash, skip Step 2, and do not emit "Scheme 'none' verified"
    call_log.clear()
    bogus_item = {
        "id": "bog_1",
        "argument": "unknown_schemes_case statement.",
        "context": None,
    }
    res_bog = classify_vbc(bogus_item, llm, candidate_classes=COCOLOFA_FALLACY_CLASSES)
    assert len(call_log) == 1
    assert res_bog["detected_scheme"] == "none"
    assert res_bog["predicted_fine_label"] == "Valid"
    assert res_bog["predicted_label"] == "Valid"
    assert res_bog["verifications"] == []
    assert "Scheme 'none'" not in res_bog["explanation"]

    # 5. VBC_Ablated passes both schemes and author_stance into Step 3 ablated prompt
    call_log.clear()
    abl_llm = LLMClient(cache_path=str(tmp_path / "cache_ablated.db"), transport=mock_transport)
    res_abl = classify_vbc_ablated(collision_item, abl_llm, candidate_classes=COCOLOFA_FALLACY_CLASSES)
    assert len(call_log) == 2
    assert "sample_generalization" in call_log[1]
    assert "consequence_chain" in call_log[1]
    assert "asserting" in call_log[1]
    assert res_abl["primary_scheme"] == "sample_generalization"
    assert res_abl["secondary_scheme"] == "consequence_chain"
    assert res_abl["author_stance"] == "asserting"
    assert res_abl["predicted_label"] == "Slippery Slope"


def test_vbc_step1_is_context_blind_and_invariant_across_triplet(tmp_path: Path):
    """Verify Step 1 sees only the target argument (never external context) and reuses cache across triplets."""
    seen_prompts = []

    def mock_transport(messages, model, temperature):
        seen_prompts.append(messages[-1]["content"])
        return (
            '{"primary_scheme": "authority_citation", '
            '"secondary_scheme": "popular_consensus", '
            '"author_stance": "asserting", '
            '"rationale": "Cites Dr. Meyer."}'
        )

    llm = LLMClient(cache_path=str(tmp_path / "cache.db"), transport=mock_transport)
    shared_arg = "Dr. Meyer won a Nobel Prize and says vitamin C cures viruses, so it works."
    bare = {"id": "t01_bare", "argument": shared_arg, "context": ""}
    supp = {
        "id": "t01_supp",
        "argument": shared_arg,
        "context": "Dr. Meyer specialized in clinical immunology and led replicated trials.",
    }
    und = {
        "id": "t01_und",
        "argument": shared_arg,
        "context": "Dr. Meyer is a quantum chemist with no medical training.",
    }

    r_bare = run_vbc_step1(bare, llm)
    r_supp = run_vbc_step1(supp, llm)
    r_und = run_vbc_step1(und, llm)

    assert r_bare == r_supp == r_und
    assert len(seen_prompts) == 1
    assert shared_arg in seen_prompts[0]
    assert "clinical immunology" not in seen_prompts[0]
    assert "quantum chemist" not in seen_prompts[0]
    assert "Context:" not in seen_prompts[0]


def test_vbc_step2_abstention_prompt_override_and_warrant_fallback(tmp_path: Path):
    """Verify bare Step 2 prompt avoids warrant-absence self-violation, allow_abstention override works, and fallback is flagged."""
    step2_prompts = []

    def mock_transport(messages, model, temperature):
        prompt = messages[-1]["content"]
        if "VBC STEP 1" in prompt:
            return (
                '{"primary_scheme": "naturalness_appeal", '
                '"secondary_scheme": "tradition_appeal", '
                '"author_stance": "asserting", '
                '"rationale": "Appeals to nature."}'
            )
        step2_prompts.append(prompt)
        if "explicit_violation" in prompt:
            return json.dumps(
                {
                    "scheme_usage": {"naturalness_appeal": True, "tradition_appeal": False},
                    "verifications": [
                        {"scheme_id": "naturalness_appeal", "question_id": "q_9_1", "state": "Violated", "evidence": "Contradicted"},
                        {"scheme_id": "naturalness_appeal", "question_id": "q_9_2", "state": "Satisfied", "evidence": "Ok"},
                    ],
                }
            )
        return json.dumps(
            {
                "scheme_usage": {"naturalness_appeal": True, "tradition_appeal": False},
                "verifications": [
                    {"scheme_id": "naturalness_appeal", "question_id": "q_9_1", "state": "Not Mentioned", "evidence": "Missing warrant"},
                    {"scheme_id": "naturalness_appeal", "question_id": "q_9_2", "state": "Not Mentioned", "evidence": "Missing risk data"},
                ],
            }
        )

    llm = LLMClient(cache_path=str(tmp_path / "cache.db"), transport=mock_transport)

    # 1. Bare claim (c = empty) uses evidence-sensitive abstention prompt without burden-of-proof conflict
    bare_item = {"id": "b1", "argument": "Natural remedies are gentler.", "context": ""}
    res_bare = classify_vbc(bare_item, llm)
    assert res_bare["predicted_fine_label"] == "Not Enough Context"
    assert res_bare["warrant_fallback_triggered"] is False
    assert "do not mark violated merely because external supporting context is absent" in step2_prompts[0].lower()
    assert "without concrete substantiating warrant" not in step2_prompts[0].lower()

    # 2. Explicit allow_abstention=False on a contextless self-contained text (e.g. MAFALDA)
    #    switches Step 2 to burden-of-proof mode and marks warrant_fallback_triggered=True when q_9_1 is Not Mentioned
    mafalda_item = {"id": "m1", "argument": "Natural remedies are gentler.", "context": ""}
    res_mafalda = classify_vbc(mafalda_item, llm, allow_abstention=False)
    assert len(step2_prompts) == 2
    assert "without concrete substantiating warrant" in step2_prompts[1].lower()
    assert res_mafalda["predicted_fine_label"] == "Appeal to Nature"
    assert res_mafalda["violated_question_id"] == "q_9_1"
    assert res_mafalda["warrant_fallback_triggered"] is True

    # 3. Explicit Violated with context does NOT set warrant_fallback_triggered
    ctx_viol = {"id": "c1", "argument": "explicit_violation natural oil is better.", "context": "Lab test shows dermatitis."}
    res_viol = classify_vbc(ctx_viol, llm)
    assert res_viol["predicted_fine_label"] == "Appeal to Nature"
    assert res_viol["warrant_fallback_triggered"] is False


def test_llm_client_usage_telemetry_and_legacy_db_migration(tmp_path: Path):
    """Verify legacy 4-column cache migrates cleanly and HTTP usage/latency stats replay on cache hits."""
    import sqlite3

    cache_file = tmp_path / "legacy_cache.db"
    with sqlite3.connect(cache_file) as conn:
        conn.execute(
            "CREATE TABLE responses (cache_key TEXT PRIMARY KEY, model TEXT, response_text TEXT, created_at TEXT)"
        )
        conn.execute(
            "INSERT INTO responses VALUES ('old_key', 'test', '{\"ok\": true}', '2026-11-01T00:00:00Z')"
        )

    class UsageHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            resp = json.dumps(
                {
                    "choices": [{"message": {"content": '{"predicted_label": "Valid"}'}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), UsageHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = LLMClient(
            model="lmstudio/qwen2.5-7b-instruct",
            base_url=f"http://127.0.0.1:{port}",
            cache_path=str(cache_file),
        )
        # Legacy row preserved after schema migration
        with sqlite3.connect(cache_file) as conn:
            assert conn.execute("SELECT response_text FROM responses WHERE cache_key='old_key'").fetchone()[0] == '{"ok": true}'

        # Live call records tokens & latency
        out1 = client.complete_json("sys", "user prompt 1")
        assert out1 == {"predicted_label": "Valid"}
        stats_live = client.get_usage_stats(num_items=1)
        assert stats_live["total_requests"] == 1
        assert stats_live["live_calls"] == 1
        assert stats_live["cache_hits"] == 0
        assert stats_live["prompt_tokens"] == 120
        assert stats_live["completion_tokens"] == 30
        assert stats_live["total_tokens"] == 150
        assert stats_live["mean_latency_ms"] is not None and stats_live["mean_latency_ms"] >= 0.0

        # Reset stats, repeat same prompt -> cache hit replays persisted token counts
        client.reset_usage_stats()
        out2 = client.complete_json("sys", "user prompt 1")
        assert out2 == {"predicted_label": "Valid"}
        stats_cached = client.get_usage_stats(num_items=1)
        assert stats_cached["total_requests"] == 1
        assert stats_cached["live_calls"] == 0
        assert stats_cached["cache_hits"] == 1
        assert stats_cached["prompt_tokens"] == 120
        assert stats_cached["completion_tokens"] == 30
        assert stats_cached["total_tokens"] == 150
        assert stats_cached["calls_per_item"] == 1.0

        # Decoding metadata distinguishes temperature-honoring vs gemini-3.5-flash-lite
        meta_local = client.decoding_metadata()
        assert meta_local["temperature_honored"] is True
        gemini_meta = LLMClient(
            model="gemini-3.5-flash-lite",
            api_key="dummy",
            cache_path=str(cache_file),
        ).decoding_metadata()
        assert gemini_meta["temperature_honored"] is False
    finally:
        server.shutdown()
        server.server_close()


def test_run_models_on_dataset_logs_inference_stats_and_fallback(tmp_path: Path):
    """Verify run_models_on_dataset attaches inference_stats (calls/item, wall_time_s) and warrant_fallback_count."""
    from scripts.run_experiments import run_models_on_dataset

    def mock_transport(messages, model, temperature):
        prompt = messages[-1]["content"]
        if "VBC STEP 1" in prompt:
            return '{"primary_scheme": "authority_citation", "secondary_scheme": "popular_consensus", "author_stance": "asserting", "rationale": "Cites expert"}'
        if "VBC STEP 2" in prompt:
            return json.dumps(
                {
                    "scheme_usage": {"authority_citation": True, "popular_consensus": False},
                    "verifications": [
                        {"scheme_id": "authority_citation", "question_id": "q_1_1", "state": "Not Mentioned", "evidence": "No creds"},
                        {"scheme_id": "authority_citation", "question_id": "q_1_2", "state": "Satisfied", "evidence": "Ok"},
                    ],
                }
            )
        return '{"predicted_label": "Appeal to Authority", "reasoning": "Authority", "explanation": "Authority"}'

    llm = LLMClient(cache_path=str(tmp_path / "cache.db"), transport=mock_transport)
    items = [
        {
            "id": "x1",
            "condition": "benchmark",
            "argument": "Dr. X says this works.",
            "context": "News article without credentials.",
            "true_label": "Appeal to Authority",
        }
    ]
    metrics_by_model, _ = run_models_on_dataset(items, llm, COCOLOFA_FALLACY_CLASSES, "TestSet")
    assert metrics_by_model["ZeroShot"]["inference_stats"]["calls_per_item"] == 1.0
    assert metrics_by_model["CoT"]["inference_stats"]["calls_per_item"] == 1.0
    assert metrics_by_model["VBC"]["inference_stats"]["calls_per_item"] == 2.0
    assert metrics_by_model["VBC"]["inference_stats"]["wall_time_s"] >= 0.0
    assert metrics_by_model["VBC"]["warrant_fallback_count"] == 1


def test_merge_blind_triplets_validation_expansion_and_idempotency(tmp_path: Path):
    """Verify blind triplet merge expands compact records, tags splits, rejects duplicates, and is idempotent."""
    from scripts.merge_blind_triplets import merge_blind_triplets, validate_and_expand_blind_triplets

    # 1. Existing v1 triplet without 'split' key
    v1_items = [
        {
            "id": "t01_bare",
            "triplet_id": "t01",
            "condition": "bare",
            "scheme_id": "authority_citation",
            "fallacy_type": "Appeal to Authority",
            "domain": "nutrition",
            "argument": "Arg 1",
            "context": "",
            "true_label": "Not Enough Context",
        },
        {
            "id": "t01_supporting",
            "triplet_id": "t01",
            "condition": "supporting",
            "scheme_id": "authority_citation",
            "fallacy_type": "Appeal to Authority",
            "domain": "nutrition",
            "argument": "Arg 1",
            "context": "Support 1",
            "true_label": "Valid",
        },
        {
            "id": "t01_undermining",
            "triplet_id": "t01",
            "condition": "undermining",
            "scheme_id": "authority_citation",
            "fallacy_type": "Appeal to Authority",
            "domain": "nutrition",
            "argument": "Arg 1",
            "context": "Undermine 1",
            "true_label": "Appeal to Authority",
        },
    ]
    triplets_file = tmp_path / "context_triplets.json"
    triplets_file.write_text(json.dumps(v1_items, indent=2), encoding="utf-8")

    # 2. Blind batch folder with compact triplet record
    batch_dir = tmp_path / "batches"
    batch_dir.mkdir()
    blind_record = [
        {
            "triplet_id": "t45",
            "fallacy_type": "False Cause",
            "domain": "public_utilities",
            "argument": "After switching treatment, leaks doubled.",
            "supporting_context": "Lab tests showed chemical pitting from the new treatment.",
            "undermining_context": "Line pressure jumped twenty-five psi the same week causing fatigue cracks.",
        }
    ]
    (batch_dir / "06_false_cause.json").write_text(json.dumps(blind_record, indent=2), encoding="utf-8")

    # 3. Merge tags original_v1 + expands blind_v2 with mapped scheme_id
    summary1 = merge_blind_triplets(triplets_file, batch_dir)
    merged = json.loads(triplets_file.read_text(encoding="utf-8"))
    assert len(merged) == 6
    assert summary1["original_v1_triplets"] == 1
    assert summary1["blind_v2_triplets"] == 1
    assert [m["split"] for m in merged] == [
        "original_v1",
        "original_v1",
        "original_v1",
        "blind_v2",
        "blind_v2",
        "blind_v2",
    ]
    t45_items = [m for m in merged if m["triplet_id"] == "t45"]
    assert [m["id"] for m in t45_items] == ["t45_bare", "t45_supporting", "t45_undermining"]
    assert all(m["scheme_id"] == "causal_claim" for m in t45_items)
    assert [m["true_label"] for m in t45_items] == ["Not Enough Context", "Valid", "False Cause"]
    assert t45_items[0]["context"] == ""

    # 4. Re-running merge is idempotent (does not duplicate blind_v2)
    merge_blind_triplets(triplets_file, batch_dir)
    merged_again = json.loads(triplets_file.read_text(encoding="utf-8"))
    assert len(merged_again) == 6

    # 5. Rejects colliding triplet_id or unknown fallacy_type
    with pytest.raises(ValueError, match="already exists"):
        validate_and_expand_blind_triplets(blind_record, existing_triplet_ids={"t45"})
    bad_cls = [dict(blind_record[0], triplet_id="t46", fallacy_type="Bogus Fallacy")]
    with pytest.raises(ValueError, match="Unknown fallacy_type"):
        validate_and_expand_blind_triplets(bad_cls)


def test_build_cocolofa_full_test_from_local_source(tmp_path: Path):
    """Verify build_cocolofa_full_test parses local CoCoLoFa JSON with longer excerpt and parent replies."""
    from scripts.prepare_datasets import build_cocolofa_full_test

    long_body = "<p>" + ("word " * 250) + "</p>"
    raw_articles = [
        {
            "id": 99,
            "title": "Sample Policy News",
            "content": long_body,
            "comments": [
                {"id": 101, "comment": "Parent comment text.", "fallacy": "none", "respond_to": ""},
                {
                    "id": 102,
                    "comment": "Everyone agrees with me so it is true.",
                    "fallacy": "appeal to majority",
                    "respond_to": 101,
                },
            ],
        }
    ]
    src = tmp_path / "test.json"
    out = tmp_path / "cocolofa_full_test.json"
    src.write_text(json.dumps(raw_articles), encoding="utf-8")

    items = build_cocolofa_full_test(output_path=str(out), source_path=str(src), max_body_chars=1000)
    assert len(items) == 2
    assert out.exists()
    assert items[0]["id"] == "cocolofa_101"
    assert items[0]["true_label"] == "Valid"
    assert items[0]["parent_comment"] == ""
    assert len(items[0]["context"]) > 700  # longer than old 600-char truncation
    assert items[1]["id"] == "cocolofa_102"
    assert items[1]["true_label"] == "Appeal to Majority"
    assert items[1]["parent_comment"] == "Parent comment text."
    assert 'Replying to comment: "Parent comment text."' in items[1]["context"]


def test_run_experiments_supports_cocolofa_full_dataset():
    """Verify run_experiments exposes cocolofa_full spec pointing to data/cocolofa_full_test.json."""
    from scripts.run_experiments import DATASET_SPECS, build_arg_parser

    assert "cocolofa_full" in DATASET_SPECS
    spec = DATASET_SPECS["cocolofa_full"]
    assert spec["filename"] == "cocolofa_full_test.json"
    assert spec["classes"] == COCOLOFA_FALLACY_CLASSES
    assert spec["is_triplets"] is False

    parsed = build_arg_parser().parse_args(["--dataset", "cocolofa_full", "--limit", "5"])
    assert parsed.dataset == "cocolofa_full"
    assert parsed.limit == 5


def test_build_scheme_foils_cocolofa_from_local_csv(tmp_path: Path):
    """Verify Scheme Foils CSV loader preserves all judge_overall rows, maps schemes, and disables abstention."""
    from scripts.prepare_datasets import build_scheme_foils_cocolofa

    sf_csv = (
        "fallacy_type,id,generated,judge_register,judge_overall\n"
        'appeal to authority,1,"Legal scholars in this field explain the rule.",yes,pass\n'
        'appeal to tradition,1,"Keeping the audited archive avoids data loss.",borderline,needs_review\n'
    )
    src = tmp_path / "cocolofa_task5_final.csv"
    out = tmp_path / "scheme_foils_cocolofa.json"
    src.write_text(sf_csv, encoding="utf-8")

    items = build_scheme_foils_cocolofa(output_path=str(out), source_path=str(src))
    assert len(items) == 2
    assert len({x["id"] for x in items}) == 2
    assert all(x["true_label"] == "Valid" for x in items)
    assert all(x["context"] == "" for x in items)
    assert all(x["allow_abstention"] is False for x in items)
    assert [x["matched_fallacy_class"] for x in items] == ["Appeal to Authority", "Appeal to Tradition"]
    assert [x["scheme_id"] for x in items] == ["authority_citation", "tradition_appeal"]
    assert [x["judge_overall"] for x in items] == ["pass", "needs_review"]


def test_run_experiments_scheme_foils_disables_abstention_and_computes_per_scheme_fpr(tmp_path: Path):
    """Verify scheme_foils runs VBC with allow_abstention=False and reports per_scheme_fpr."""
    from scripts.run_experiments import DATASET_SPECS, build_arg_parser, run_models_on_dataset

    assert "scheme_foils" in DATASET_SPECS
    spec = DATASET_SPECS["scheme_foils"]
    assert spec["filename"] == "scheme_foils_cocolofa.json"
    assert spec["classes"] == COCOLOFA_FALLACY_CLASSES
    assert spec["allow_abstention"] is False

    parsed = build_arg_parser().parse_args(["--dataset", "scheme_foils"])
    assert parsed.dataset == "scheme_foils"

    seen_step2_prompts = []

    def mock_transport(messages, model, temperature):
        prompt = messages[-1]["content"]
        if "VBC STEP 1" in prompt:
            if "longstanding" in prompt.lower():
                return '{"primary_scheme": "tradition_appeal", "secondary_scheme": "authority_citation", "author_stance": "asserting", "rationale": "Tradition"}'
            return '{"primary_scheme": "authority_citation", "secondary_scheme": "popular_consensus", "author_stance": "asserting", "rationale": "Authority"}'
        if "VBC STEP 2" in prompt:
            seen_step2_prompts.append(prompt)
            if "longstanding" in prompt.lower():
                return json.dumps(
                    {
                        "scheme_usage": {"tradition_appeal": True, "authority_citation": False},
                        "verifications": [
                            {"scheme_id": "tradition_appeal", "question_id": "q_10_1", "state": "Not Mentioned", "evidence": "Unstated"},
                            {"scheme_id": "tradition_appeal", "question_id": "q_10_2", "state": "Satisfied", "evidence": "Ok"},
                        ],
                    }
                )
            return json.dumps(
                {
                    "scheme_usage": {"authority_citation": True, "popular_consensus": False},
                    "verifications": [
                        {"scheme_id": "authority_citation", "question_id": "q_1_1", "state": "Satisfied", "evidence": "Domain scholar"},
                        {"scheme_id": "authority_citation", "question_id": "q_1_2", "state": "Satisfied", "evidence": "Backed"},
                    ],
                }
            )
        return '{"predicted_label": "Appeal to Authority", "reasoning": "Authority", "explanation": "Authority"}'

    llm = LLMClient(cache_path=str(tmp_path / "cache.db"), transport=mock_transport)
    items = [
        {
            "id": "sf_1",
            "condition": "scheme_foil_matched",
            "matched_fallacy_class": "Appeal to Authority",
            "scheme_id": "authority_citation",
            "argument": "Legal scholars in international law analyzed this clause.",
            "context": "",
            "allow_abstention": False,
            "true_label": "Valid",
        },
        {
            "id": "sf_2",
            "condition": "scheme_foil_matched",
            "matched_fallacy_class": "Appeal to Tradition",
            "scheme_id": "tradition_appeal",
            "argument": "Keeping the longstanding tradition avoids disruption.",
            "context": "",
            "allow_abstention": False,
            "true_label": "Valid",
        },
    ]

    metrics_by_model, preds_by_model = run_models_on_dataset(
        items,
        llm,
        COCOLOFA_FALLACY_CLASSES,
        "Scheme Foils",
        allow_abstention=False,
    )
    # VBC must NOT abstain with Not Enough Context when allow_abstention=False
    assert all(p["predicted_fine_label"] != "Not Enough Context" for p in preds_by_model["VBC"])
    assert all("without concrete substantiating warrant" in p.lower() for p in seen_step2_prompts)
    assert metrics_by_model["VBC"]["fpr_all_valid"] == pytest.approx(0.5)
    assert metrics_by_model["VBC"]["per_scheme_fpr"] == {
        "Appeal to Authority": 0.0,
        "Appeal to Tradition": 1.0,
    }


def test_llm_client_thread_safety_and_max_tokens(tmp_path: Path):
    """Verify LLMClient safely handles concurrent workers, WAL SQLite caching, and max_tokens payload."""
    from concurrent.futures import ThreadPoolExecutor

    received_bodies = []
    body_lock = threading.Lock()

    class ThreadedHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            with body_lock:
                received_bodies.append(body)
            resp = json.dumps(
                {
                    "choices": [{"message": {"content": '{"predicted_label": "Valid"}'}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format, *args):
            pass

    from http.server import ThreadingHTTPServer

    server = ThreadingHTTPServer(("127.0.0.1", 0), ThreadedHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = LLMClient(
            model="Qwen/Qwen2.5-7B-Instruct",
            base_url=f"http://127.0.0.1:{port}/v1",
            cache_path=str(tmp_path / "threaded_cache.db"),
            max_tokens=512,
        )
        prompts = [f"prompt #{i}" for i in range(16)]
        with ThreadPoolExecutor(max_workers=8) as pool:
            outputs = list(pool.map(lambda p: client.complete_json("sys", p), prompts))

        assert len(outputs) == 16
        assert all(o == {"predicted_label": "Valid"} for o in outputs)
        assert len(received_bodies) == 16
        assert all(b.get("max_tokens") == 512 for b in received_bodies)
        stats = client.get_usage_stats(num_items=16)
        assert stats["total_requests"] == 16
        assert stats["live_calls"] == 16
        assert stats["prompt_tokens"] == 1600
        assert stats["completion_tokens"] == 400
        assert client.decoding_metadata()["max_tokens"] == 512
    finally:
        server.shutdown()
        server.server_close()


def test_run_models_on_dataset_concurrent_preserves_order_and_eval_suite(tmp_path: Path):
    """Verify --workers runs concurrently in exact input order and --dataset eval_suite parses cleanly."""
    import time
    from scripts.run_experiments import build_arg_parser, run_models_on_dataset

    parsed = build_arg_parser().parse_args(
        ["--dataset", "eval_suite", "--workers", "8", "--max-tokens", "1024"]
    )
    assert parsed.dataset == "eval_suite"
    assert parsed.workers == 8
    assert parsed.max_tokens == 1024

    def delayed_transport(messages, model, temperature):
        prompt = messages[-1]["content"]
        # Reverse delay so later items finish faster if truly concurrent
        if "item_0" in prompt:
            time.sleep(0.03)
        elif "item_1" in prompt:
            time.sleep(0.01)
        if "VBC STEP 1" in prompt:
            return '{"primary_scheme": "authority_citation", "secondary_scheme": "popular_consensus", "author_stance": "asserting", "rationale": "Ok"}'
        if "VBC STEP 2" in prompt:
            return json.dumps(
                {
                    "scheme_usage": {"authority_citation": True, "popular_consensus": False},
                    "verifications": [
                        {"scheme_id": "authority_citation", "question_id": "q_1_1", "state": "Satisfied", "evidence": "Ok"},
                        {"scheme_id": "authority_citation", "question_id": "q_1_2", "state": "Satisfied", "evidence": "Ok"},
                    ],
                }
            )
        return '{"predicted_label": "Valid", "reasoning": "Ok", "explanation": "Ok"}'

    llm = LLMClient(cache_path=str(tmp_path / "cache.db"), transport=delayed_transport)
    items = [
        {
            "id": f"item_{i}",
            "condition": "benchmark",
            "argument": f"Argument item_{i} citing a verified specialist.",
            "context": "Specialist confirmed.",
            "true_label": "Valid",
        }
        for i in range(6)
    ]
    metrics_by_model, preds_by_model = run_models_on_dataset(
        items, llm, COCOLOFA_FALLACY_CLASSES, "ConcurrentTest", workers=4
    )
    for model_name in ("ZeroShot", "CoT", "VBC_Ablated", "VBC"):
        assert [p["instance_id"] for p in preds_by_model[model_name]] == [f"item_{i}" for i in range(6)]
    assert metrics_by_model["VBC"]["inference_stats"]["calls_per_item"] == 2.0


def test_extract_json_handles_raw_newlines_and_unescaped_inner_quotes():
    """Verify extract_json_object parses multi-line CoT strings (raw control chars) and unescaped inner quotes."""
    raw_multiline = (
        '{"reasoning": "Step 1: Check premises.\n'
        'Step 2: Context confirms mechanism.\tNo confounders.", '
        '"predicted_label": "Valid"}'
    )
    assert extract_json_object(raw_multiline) == {
        "reasoning": "Step 1: Check premises.\nStep 2: Context confirms mechanism.\tNo confounders.",
        "predicted_label": "Valid",
    }

    raw_inner_quotes = (
        '{"reasoning": "The speaker says "everyone agrees" without citing any survey data.", '
        '"predicted_label": "Appeal to Majority"}'
    )
    assert extract_json_object(raw_inner_quotes) == {
        "reasoning": 'The speaker says "everyone agrees" without citing any survey data.',
        "predicted_label": "Appeal to Majority",
    }


def test_complete_json_breaks_greedy_truncation_loop_with_retry_temperature(tmp_path: Path):
    """Verify complete_json bumps temperature and adds concise-English reminder on retries to break truncation loops."""
    seen_calls = []

    def looping_transport(messages, model, temperature):
        seen_calls.append((temperature, messages[-1]["content"]))
        if temperature == 0.0:
            # Simulates Qwen2.5 greedy code-switching & max_tokens truncation
            return '{"predicted_label": "Appeal to Tradition", "explanation": "The argument relies on tradition and延续这一逻辑...'
        return '{"predicted_label": "Appeal to Tradition", "explanation": "Relies on past habit without current justification."}'

    client = LLMClient(
        model="Qwen/Qwen2.5-7B-Instruct",
        temperature=0.0,
        cache_path=str(tmp_path / "retry_temp.db"),
        transport=looping_transport,
    )
    res = client.complete_json("sys", "classify this item")
    assert res["predicted_label"] == "Appeal to Tradition"
    assert len(seen_calls) == 2
    assert seen_calls[0][0] == 0.0
    assert seen_calls[1][0] > 0.0
    assert "english" in seen_calls[1][1].lower()
    assert client.get_usage_stats()["json_retries"] == 1


def test_build_cocolofa_dev_and_dev_sample_from_local_source(tmp_path: Path):
    """Verify CoCoLoFa dev and stratified dev-sample builders preserve parent context and class balance."""
    from scripts.prepare_datasets import build_cocolofa_dev, build_cocolofa_dev_sample

    comments = []
    cid = 1
    for raw_f in (
        "appeal to authority",
        "appeal to majority",
        "appeal to nature",
        "appeal to tradition",
        "appeal to worse problems",
        "false dilemma",
        "hasty generalization",
        "slippery slope",
    ):
        for i in range(3):
            comments.append({"id": cid, "comment": f"{raw_f} example {i}", "fallacy": raw_f, "respond_to": ""})
            cid += 1
    for i in range(5):
        comments.append({"id": cid, "comment": f"Valid comment {i}", "fallacy": "none", "respond_to": 1 if i == 0 else ""})
        cid += 1

    raw_articles = [{"id": 77, "title": "Dev Article", "content": "<p>Article body text.</p>", "comments": comments}]
    src = tmp_path / "dev.json"
    out_dev = tmp_path / "cocolofa_dev.json"
    out_sample = tmp_path / "cocolofa_dev_sample.json"
    src.write_text(json.dumps(raw_articles), encoding="utf-8")

    dev_items = build_cocolofa_dev(output_path=str(out_dev), source_path=str(src), max_body_chars=1500)
    assert len(dev_items) == 29
    assert out_dev.exists()
    assert any(it["parent_comment"] != "" for it in dev_items)

    sample_items = build_cocolofa_dev_sample(
        output_path=str(out_sample),
        source_path=str(src),
        seed=42,
        fallacy_per_class=2,
        valid_count=3,
    )
    assert len(sample_items) == 19
    assert out_sample.exists()
    counts = Counter(it["true_label"] for it in sample_items)
    assert counts["Valid"] == 3
    for cls in COCOLOFA_FALLACY_CLASSES:
        assert counts[cls] == 2


def test_run_experiments_supports_cocolofa_dev_and_dev_suite():
    """Verify run_experiments registers cocolofa_dev, cocolofa_dev_sample, and dev_suite CLI options."""
    from scripts.run_experiments import DATASET_SPECS, build_arg_parser

    assert DATASET_SPECS["cocolofa_dev"]["filename"] == "cocolofa_dev.json"
    assert DATASET_SPECS["cocolofa_dev_sample"]["filename"] == "cocolofa_dev_sample.json"
    for choice in ("cocolofa_dev", "cocolofa_dev_sample", "dev_suite"):
        parsed = build_arg_parser().parse_args(["--dataset", choice])
        assert parsed.dataset == choice


def test_llm_client_disable_thinking_payload_cache_and_null_content(tmp_path: Path):
    """Verify disable_thinking sends chat_template_kwargs, isolates cache keys, and retries null content."""
    from scripts.run_experiments import build_arg_parser

    assert build_arg_parser().parse_args([]).disable_thinking is False
    assert build_arg_parser().parse_args(["--disable-thinking"]).disable_thinking is True

    received_bodies = []

    class ThinkingHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received_bodies.append(body)
            if len(received_bodies) == 1:
                resp_obj = {"choices": [{"message": {"content": None, "reasoning": "cut off"}}]}
            else:
                resp_obj = {"choices": [{"message": {"content": '{"predicted_label": "Valid"}'}}]}
            resp = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), ThinkingHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        cache_file = tmp_path / "think_cache.db"
        client_off = LLMClient(
            model="Qwen/Qwen3.5-9B",
            base_url=f"http://127.0.0.1:{port}/v1",
            cache_path=str(cache_file),
            disable_thinking=True,
        )
        out = client_off.complete_json("sys", "test prompt")
        assert out == {"predicted_label": "Valid"}
        assert len(received_bodies) == 2
        assert all(b.get("chat_template_kwargs") == {"enable_thinking": False} for b in received_bodies)
        assert client_off.decoding_metadata()["disable_thinking"] is True

        # Default disable_thinking=False does not send chat_template_kwargs and does not collide in cache
        client_default = LLMClient(
            model="Qwen/Qwen3.5-9B",
            base_url=f"http://127.0.0.1:{port}/v1",
            cache_path=str(cache_file),
            disable_thinking=False,
        )
        out2 = client_default.complete_json("sys", "test prompt")
        assert out2 == {"predicted_label": "Valid"}
        assert len(received_bodies) == 3
        assert "chat_template_kwargs" not in received_bodies[2]
        assert client_default.decoding_metadata()["disable_thinking"] is False
    finally:
        server.shutdown()
        server.server_close()













