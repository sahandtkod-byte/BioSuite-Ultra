"""Safe invocation: classification, validation, confinement, timeouts, results."""
import json
import threading
import time

import pytest

from biosuite.agent import invoker
from biosuite.agent.errors import AgentError
from biosuite.agent.gateway import Gateway
from biosuite.agent.idempotency import IdempotencyCache
from biosuite.capabilities import agent_schemas


def failure(call, code):
    with pytest.raises(AgentError) as excinfo:
        call()
    assert excinfo.value.code == code, excinfo.value.message
    return excinfo.value


# ── happy path ──────────────────────────────────────────────────────────────

def test_gc_content_returns_a_structured_result():
    outcome = invoker.invoke_capability("sequence.gc_content", {"seq": "ATCG-"})
    assert outcome["result"] == 50.0
    assert outcome["safety_class"] == "read_only"
    assert outcome["engine"] == "builtin"
    assert isinstance(outcome["elapsed_ms"], float)


def test_gapped_and_dotted_literals_reach_the_core():
    assert invoker.invoke_capability(
        "sequence.gc_content", {"seq": "ATCG."})["result"] == 50.0


def test_an_iupac_error_from_the_core_is_reported_not_masked():
    error = failure(lambda: invoker.invoke_capability(
        "sequence.gc_content", {"seq": "ATCG123"}), "EXECUTION_ERROR")
    assert error.details["exception"] == "ValueError"


def test_every_invocable_example_runs_or_reports_a_documented_refusal():
    """Each example must be accepted by the gateway (not refused before the core)."""
    refused = {"ENGINE_UNAVAILABLE", "NETWORK_DISABLED", "PATH_NOT_ALLOWED"}
    checked = 0
    for row in agent_schemas.descriptors():
        if row["invocation"] == "unsupported" or not row["examples"]:
            continue
        arguments = row["examples"][0]["arguments"]
        try:
            outcome = invoker.invoke_capability(row["capability_id"], arguments)
        except AgentError as exc:
            assert exc.code in refused | {"EXECUTION_ERROR"}, (
                row["capability_id"], exc.code, exc.message)
        else:
            json.dumps(outcome["result"], allow_nan=False)
        checked += 1
    assert checked >= 45


# ── refusals ────────────────────────────────────────────────────────────────

def test_unknown_capability():
    failure(lambda: invoker.invoke_capability("no.such", {}), "UNKNOWN_CAPABILITY")


def test_unsafe_capabilities_are_refused_with_a_reason():
    error = failure(lambda: invoker.invoke_capability("utils.save_config", {}),
                    "SAFETY_REFUSED")
    assert error.details["safety_class"] == "unsafe"
    assert "sandbox" in error.message


def test_unsupported_capabilities_name_why():
    failure(lambda: invoker.invoke_capability("validators.validate_sequence", {}),
            "CAPABILITY_UNSUPPORTED")


def test_missing_required_arguments_are_rejected():
    error = failure(lambda: invoker.invoke_capability("sequence.gc_content", {}),
                    "INVALID_ARGUMENTS")
    assert error.details["violations"][0]["rule"] == "required"


def test_unknown_arguments_are_rejected():
    error = failure(lambda: invoker.invoke_capability(
        "sequence.gc_content", {"seq": "ATCG", "evil": "--rm"}), "INVALID_ARGUMENTS")
    assert error.details["violations"][0]["rule"] == "additionalProperties"


def test_shell_metacharacters_reach_no_shell(tmp_path):
    marker = tmp_path / "pwned"
    failure(lambda: invoker.invoke_capability(
        "sequence.gc_content",
        {"seq": f"ATCG; touch {marker} && echo $(id)"}), "EXECUTION_ERROR")
    assert not marker.exists()


def test_prepare_arguments_confines_every_path_mode(tmp_path):
    (tmp_path / "in.fq").write_text("@r\nATCG\n+\nIIII\n", encoding="utf-8")
    (tmp_path / "index").mkdir()
    (tmp_path / "db").mkdir()
    (tmp_path / "db" / "nt.fa").write_text(">x\nATCG\n", encoding="utf-8")
    descriptor = {"path_modes": {
        "input": "input_file",
        "indir": "input_dir",
        "output": "output_file",
        "outdir": "output_dir",
        "database": "input_conditional",
    }}
    prepared = invoker._prepare_arguments(
        descriptor,
        {"input": "in.fq", "indir": "index", "output": "new/result.txt",
         "outdir": "newdir", "database": "db/nt.fa"}, tmp_path)
    assert prepared["input"] == str((tmp_path / "in.fq").resolve())
    assert prepared["indir"] == str((tmp_path / "index").resolve())
    assert prepared["output"] == str((tmp_path / "new" / "result.txt").resolve())
    assert prepared["outdir"] == str((tmp_path / "newdir").resolve())
    assert prepared["database"] == str((tmp_path / "db" / "nt.fa").resolve())
    assert (tmp_path / "newdir").is_dir()
    assert (tmp_path / "new").is_dir()

    plain = invoker._prepare_arguments(descriptor, {"database": "nt"}, tmp_path)
    assert plain["database"] == "nt"
    auto_dir = invoker._prepare_arguments(descriptor, {"database": "./db"}, tmp_path)
    assert auto_dir["database"] == str((tmp_path / "db").resolve())

    failure(lambda: invoker._prepare_arguments(
        descriptor, {"input": "../outside.fq"}, tmp_path), "PATH_NOT_ALLOWED")
    failure(lambda: invoker._prepare_arguments(
        descriptor, {"indir": "in.fq"}, tmp_path), "PATH_NOT_ALLOWED")
    failure(lambda: invoker._prepare_arguments(
        descriptor, {"database": "../outside"}, tmp_path), "PATH_NOT_ALLOWED")


def test_prepare_arguments_accepts_legacy_path_parameters(tmp_path):
    (tmp_path / "in.fa").write_text(">x\nATCG\n", encoding="utf-8")
    prepared = invoker._prepare_arguments(
        {"path_parameters": ["filepath"]}, {"filepath": "in.fa"}, tmp_path)
    assert prepared["filepath"] == str((tmp_path / "in.fa").resolve())


def test_conditional_names_are_not_treated_as_paths():
    assert not invoker._looks_like_path("nt")
    assert invoker._looks_like_path("db/nt")
    assert invoker._looks_like_path("db\\nt")
    assert invoker._looks_like_path("../db")
    assert invoker._looks_like_path("~/db")
    assert invoker._looks_like_path("C:\\db")


def test_output_parameters_are_confined_before_any_engine_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("BIOSUITE_AGENT_SANDBOX", str(tmp_path))
    (tmp_path / "in.pdb").write_text("", encoding="utf-8")
    failure(lambda: invoker.invoke_capability(
        "md_simulation.run_simulation",
        {"pdb_file": "in.pdb", "output_pdb": "../escape.pdb"}), "PATH_NOT_ALLOWED")
    assert not (tmp_path.parent / "escape.pdb").exists()
    failure(lambda: invoker.invoke_capability(
        "trimming.trim_pair_end",
        {"input_r1": "../r1.fq", "input_r2": "r2.fq"}), "PATH_NOT_ALLOWED")


def test_non_object_arguments_and_nan_are_refused():
    failure(lambda: invoker.invoke_capability("sequence.gc_content", ["ATCG"]),
            "INVALID_ARGUMENTS")
    failure(lambda: invoker.invoke_capability("sequence.gc_content",
                                              {"seq": float("nan")}),
            "INVALID_ARGUMENTS")


def test_oversized_payload_is_refused(monkeypatch):
    monkeypatch.setattr(invoker, "MAX_ARGUMENT_BYTES", 32)
    failure(lambda: invoker.invoke_capability(
        "sequence.gc_content", {"seq": "A" * 100}), "PAYLOAD_TOO_LARGE")


def test_network_capabilities_are_off_by_default(monkeypatch):
    monkeypatch.delenv(invoker.NETWORK_ENV, raising=False)
    row = next(row for row in agent_schemas.descriptors()
               if row["uses_network"] and row["invocation"] != "unsupported")
    failure(lambda: invoker.invoke_capability(row["capability_id"], {}),
            "NETWORK_DISABLED")


def test_missing_external_engine_is_a_hard_error(monkeypatch):
    row = next(row for row in agent_schemas.descriptors()
               if row["engine_gate"] and row["invocation"] != "unsupported")
    monkeypatch.setattr(invoker, "_missing_engines", lambda _row: ["missingtool"])
    failure(lambda: invoker.invoke_capability(row["capability_id"], {}),
            "ENGINE_UNAVAILABLE")


def test_timeout_is_enforced():
    def slow(**_kwargs):
        time.sleep(2)

    started = time.monotonic()
    with pytest.raises(AgentError) as excinfo:
        invoker._run_with_timeout(slow, {}, 0.05)
    assert excinfo.value.code == "TIMEOUT"
    assert time.monotonic() - started < 1.5


def test_a_raising_capability_becomes_an_execution_error(monkeypatch):
    module = pytest.importorskip("biosuite.core.sequence")
    monkeypatch.setattr(module, "gc_content", lambda seq: 1 / 0)
    error = failure(lambda: invoker.invoke_capability(
        "sequence.gc_content", {"seq": "ATCG"}), "EXECUTION_ERROR")
    assert error.details["exception"] == "ZeroDivisionError"


# ── results ─────────────────────────────────────────────────────────────────

def test_non_json_results_are_refused():
    failure(lambda: invoker.project_json(object()), "RESULT_NOT_SERIALIZABLE")


def test_result_projection_handles_nested_structures():
    class Array:
        __module__ = "numpy"

        def tolist(self):
            return [1.0, 2.0]

    projected = invoker.project_json({"a": (1, 2), "b": {3, 4}, "c": Array(),
                                      "d": None})
    assert projected["a"] == [1, 2]
    assert projected["b"] == [3, 4]
    assert projected["c"] == [1.0, 2.0]


def test_numpy_scalars_and_arrays_project():
    numpy = pytest.importorskip("numpy")
    assert invoker.project_json(numpy.float64(1.5)) == 1.5
    assert invoker.project_json(numpy.array([1, 2])) == [1, 2]


def test_non_finite_floats_and_bad_keys_are_refused():
    failure(lambda: invoker.project_json({"x": float("inf")}),
            "RESULT_NOT_SERIALIZABLE")
    failure(lambda: invoker.project_json({1: "x"}), "RESULT_NOT_SERIALIZABLE")
    failure(lambda: invoker.project_json(_deep(40)), "RESULT_NOT_SERIALIZABLE")


def _deep(depth):
    value = []
    for _ in range(depth):
        value = [value]
    return value


def test_oversized_results_are_refused(monkeypatch):
    limit = agent_schemas.descriptor("sequence.gc_content")["max_result_bytes"]
    monkeypatch.setattr(invoker, "_jsonable",
                        lambda value, depth=0: "x" * (limit + 1))
    failure(lambda: invoker.invoke_capability("sequence.gc_content",
                                              {"seq": "ATCG"}),
            "RESULT_TOO_LARGE")


# ── discovery ───────────────────────────────────────────────────────────────

def test_search_is_case_insensitive_and_capped():
    found = invoker.search_capabilities("GC CONTENT", limit=5)
    assert any(row["capability_id"] == "sequence.gc_content"
               for row in found["capabilities"])
    assert found["returned"] <= 5
    assert invoker.search_capabilities("", limit=1000)["limit"] == invoker.MAX_SEARCH_LIMIT


def test_search_requires_known_tokens_and_a_valid_limit():
    assert invoker.search_capabilities("zzzz-no-match")["total_matches"] == 0
    failure(lambda: invoker.search_capabilities("gc", limit=0), "INVALID_ARGUMENTS")
    failure(lambda: invoker.search_capabilities(5), "INVALID_ARGUMENTS")


def test_search_filters_by_category():
    found = invoker.search_capabilities("", limit=50, category="sequence")
    assert found["capabilities"]
    assert {row["module"].split("/")[0] for row in
            found["capabilities"]} == {"sequence"}


def test_search_paginates_with_an_offset():
    second = invoker.search_capabilities("", limit=5, offset=5)
    assert second["offset"] == 5
    assert second["returned"] == 5
    assert second["capabilities"] == \
        invoker.search_capabilities("", limit=10)["capabilities"][5:]
    deep = invoker.search_capabilities("", limit=50, offset=340)
    assert deep["returned"] == 1
    assert deep["total_matches"] == 341
    failure(lambda: invoker.search_capabilities("", offset=-1), "INVALID_ARGUMENTS")
    failure(lambda: invoker.search_capabilities("", offset=True), "INVALID_ARGUMENTS")


def test_describe_returns_the_full_descriptor():
    row = invoker.describe_capability("sequence.gc_content")
    assert row["input_schema"]["required"] == ["seq"]
    failure(lambda: invoker.describe_capability("nope.nope"), "UNKNOWN_CAPABILITY")


def test_health_reports_versions_and_jobs():
    health = invoker.gateway_health()
    assert health["status"] == "ok"
    assert health["catalog_total"] == 341
    assert health["agent_schema_version"] == agent_schemas.AGENT_SCHEMA_VERSION
    assert health["job_capabilities"]


# ── idempotency ─────────────────────────────────────────────────────────────

def test_idempotency_replays_the_same_outcome():
    gateway = Gateway(cache=IdempotencyCache())
    first = gateway.invoke("sequence.gc_content", {"seq": "ATCG"}, "key-1")
    second = gateway.invoke("sequence.gc_content", {"seq": "ATCG"}, "key-1")
    assert second["replayed"] is True
    assert second["result"] == first["result"]


def test_idempotency_conflict_on_different_arguments():
    gateway = Gateway(cache=IdempotencyCache())
    gateway.invoke("sequence.gc_content", {"seq": "ATCG"}, "key-1")
    failure(lambda: gateway.invoke("sequence.gc_content", {"seq": "GGGG"}, "key-1"),
            "IDEMPOTENCY_CONFLICT")


def test_a_failed_call_releases_its_key():
    gateway = Gateway(cache=IdempotencyCache())
    failure(lambda: gateway.invoke("sequence.gc_content", {"seq": "ATCG123"},
                                   "key-2"), "EXECUTION_ERROR")
    retried = gateway.invoke("sequence.gc_content", {"seq": "ATCG"}, "key-2")
    assert retried["result"] == 50.0
    assert "replayed" not in retried


def test_idempotency_key_length_and_type_are_validated():
    gateway = Gateway(cache=IdempotencyCache())
    failure(lambda: gateway.invoke("sequence.gc_content", {"seq": "ATCG"}, ""),
            "INVALID_ARGUMENTS")
    failure(lambda: gateway.invoke("sequence.gc_content", {"seq": "ATCG"},
                                   "k" * 500), "INVALID_ARGUMENTS")


def test_publishing_or_dropping_an_unknown_key_is_a_no_op():
    cache = IdempotencyCache()
    cache.finish("never-reserved", 1)
    cache.abort("never-reserved")
    assert cache.begin("never-reserved", "sequence.gc_content",
                       {"seq": "ATCG"})[1] is None


def test_abort_wakes_an_identical_waiter(monkeypatch):
    cache = IdempotencyCache()
    assert cache.begin("key", "sequence.gc_content", {"seq": "ATCG"})[1] is None
    entry = cache._entries["key"]
    waiting = threading.Event()
    real_wait = entry.done.wait

    def signalling_wait(timeout=None):
        waiting.set()
        return real_wait(timeout)

    monkeypatch.setattr(entry.done, "wait", signalling_wait)
    outcome = {}

    def waiter():
        try:
            cache.begin("key", "sequence.gc_content", {"seq": "ATCG"})
        except AgentError as exc:
            outcome["code"] = exc.code

    thread = threading.Thread(target=waiter)
    thread.start()
    assert waiting.wait(2)
    cache.abort("key")
    thread.join(2)
    assert not thread.is_alive()
    assert outcome["code"] == "EXECUTION_ERROR"
    assert cache.begin("key", "sequence.gc_content", {"seq": "ATCG"})[1] is None


def test_idempotency_refuses_arguments_that_are_not_json():
    gateway = Gateway(cache=IdempotencyCache())
    failure(lambda: gateway.invoke(
        "sequence.gc_content", {"seq": float("nan")}, "nan-key"),
        "INVALID_ARGUMENTS")
