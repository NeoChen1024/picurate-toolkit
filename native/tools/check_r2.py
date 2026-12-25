"""Verify R2: EmbeddingGemma 2 text tower golden fixtures and the text embeddings HTTP API."""

from __future__ import annotations

import argparse
import base64
import json
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

import numpy as np
from _common import (
    EMBEDDINGGEMMA2_REPO,
    EMBEDDINGGEMMA2_REVISION,
    SIGLIP2_REVISION,
    SIGLIP2_TEXTS,
)
from _common import compare_tensor as _compare
from _common import free_port as _free_port
from _common import mixed_corpus
from _common import read_raw_f32 as _read_raw_f32
from _common import resolve_golden_file as _resolve_golden_file
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer as HFTokenizer

LAYER_COUNT = 24
MAX_REL_TARGET = 1e-4
MIN_COSINE_TARGET = 0.99999
GEMMA_DIMS = [128, 256, 512, 768]
GEMMA_TASKS = [
    "query",
    "document",
    "question answering",
    "fact checking",
    "code retrieval",
    "classification",
    "clustering",
    "sentence similarity",
]
SIGLIP_DATABASE_MODEL_ID = "naflexvit_so400m_patch16_siglip.v2_webli"


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    a = left.astype(np.float64)
    b = right.astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def _run(command: list[str], timeout: float = 600.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=True, text=True, capture_output=True, timeout=timeout)


def _http_json(method: str, url: str, payload: dict | None = None, timeout: float = 180.0) -> tuple[int, object]:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            return int(response.status), json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as error:
        raw = error.read()
        try:
            parsed: object = json.loads(raw.decode("utf-8"))
        except Exception:
            parsed = {"raw": raw.decode("utf-8", errors="replace")}
        return int(error.code), parsed


def _validate_embedding_response(
    status: int,
    body: object,
    *,
    model_id: str,
    count: int,
    dimensions: int,
    encoding_format: str,
) -> tuple[list[np.ndarray], list[str], dict]:
    errors: list[str] = []
    if status != 200:
        errors.append(f"HTTP {status}")
    if not isinstance(body, dict):
        errors.append("body is not an object")
        return [], errors, {}
    if body.get("object") != "list":
        errors.append(f"object={body.get('object')!r}")
    if body.get("model") != model_id:
        errors.append(f"model={body.get('model')!r}")
    data = body.get("data")
    if not isinstance(data, list):
        errors.append("data is not a list")
        data = []
    if len(data) != count:
        errors.append(f"data length {len(data)} != {count}")
    vectors: list[np.ndarray] = []
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            errors.append(f"data[{index}] is not an object")
            continue
        if item.get("object") != "embedding" or item.get("index") != index:
            errors.append(f"data[{index}] object/index mismatch")
        embedding = item.get("embedding")
        if encoding_format == "base64":
            if not isinstance(embedding, str):
                errors.append(f"data[{index}] embedding is not a base64 string")
                continue
            try:
                raw = base64.b64decode(embedding, validate=True)
            except Exception as error:
                errors.append(f"data[{index}] invalid base64: {error}")
                continue
            if len(raw) != dimensions * 4:
                errors.append(f"data[{index}] base64 payload has {len(raw)} bytes, expected {dimensions * 4}")
                continue
            vector = np.frombuffer(raw, dtype="<f4").astype(np.float64)
        else:
            if not isinstance(embedding, list) or len(embedding) != dimensions:
                errors.append(f"data[{index}] embedding length != {dimensions}")
                continue
            try:
                vector = np.asarray(embedding, dtype=np.float64)
            except Exception as error:
                errors.append(f"data[{index}] embedding is not numeric: {error}")
                continue
        vectors.append(vector)
    usage = body.get("usage")
    if not isinstance(usage, dict):
        errors.append("usage is missing")
        usage = {}
    else:
        prompt_tokens = usage.get("prompt_tokens")
        total_tokens = usage.get("total_tokens")
        if not isinstance(prompt_tokens, int) or not isinstance(total_tokens, int):
            errors.append("usage token counts are not integers")
        elif prompt_tokens <= 0 or total_tokens != prompt_tokens:
            errors.append(f"usage token counts invalid: {usage!r}")
    return vectors, errors, usage


def _check_vectors(
    vectors: list[np.ndarray],
    expected: np.ndarray,
    *,
    name: str,
    check_vector: Callable[[bool, str], None],
) -> None:
    if len(vectors) != expected.shape[0]:
        check_vector(False, f"{name}: got {len(vectors)} vectors, expected {expected.shape[0]}")
        return
    worst_cos = 1.0
    worst_abs = 0.0
    for index, vector in enumerate(vectors):
        reference = expected[index]
        if vector.shape != reference.shape:
            check_vector(False, f"{name}[{index}]: shape {vector.shape} != {reference.shape}")
            return
        cos = _cosine(vector, reference)
        max_abs = float(np.abs(vector - reference.astype(np.float64)).max())
        worst_cos = min(worst_cos, cos)
        worst_abs = max(worst_abs, max_abs)
        norm = float(np.linalg.norm(vector))
        if abs(norm - 1.0) > 1e-5:
            check_vector(False, f"{name}[{index}]: L2 norm {norm:.8f} is not 1")
            return
    check_vector(
        worst_cos >= MIN_COSINE_TARGET,
        f"{name}: min cosine {worst_cos:.9f} >= {MIN_COSINE_TARGET:g} (max_abs {worst_abs:.3e})",
    )


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=root / "target" / "release" / "picurate-cpu")
    parser.add_argument("--embeddinggemma-dir", type=Path, default=root / "models" / "embeddinggemma2-text")
    parser.add_argument("--siglip2-dir", type=Path, default=root / "models" / "siglip2-text")
    parser.add_argument(
        "--embeddinggemma-tokenizer",
        type=Path,
        default=None,
        help="reference tokenizer.json for the Python parity check",
    )
    parser.add_argument("--tokenizer-strings", type=int, default=10000)
    parser.add_argument("--isa", choices=("auto", "avx2", "avx-vnni", "avx512f", "avx512"), default="auto")
    parser.add_argument("--skip-api", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    binary = args.binary.resolve()
    gemma_blob = args.embeddinggemma_dir.resolve()
    siglip_blob = args.siglip2_dir.resolve()
    if not binary.exists():
        parser.error(f"binary {binary} not found; build release first")
    if not gemma_blob.exists():
        parser.error(f"model directory {gemma_blob} not found; run native/tools/pack_model.py --model embeddinggemma2-text")
    if not args.skip_api and not siglip_blob.exists():
        parser.error(f"model directory {siglip_blob} not found; run native/tools/pack_model.py --model siglip2-text")
    gemma_tokenizer = (
        args.embeddinggemma_tokenizer.resolve()
        if args.embeddinggemma_tokenizer
        else Path(hf_hub_download(EMBEDDINGGEMMA2_REPO, "tokenizer.json", revision=EMBEDDINGGEMMA2_REVISION))
    )

    golden_root = root / "golden"
    gemma_manifest_path = golden_root / "embeddinggemma2" / "manifest.json"
    gemma_manifest = json.loads(gemma_manifest_path.read_text(encoding="utf-8"))
    gemma_samples = {sample["name"]: sample for sample in gemma_manifest["samples"]}
    siglip_manifest = json.loads((golden_root / "siglip2" / "manifest.json").read_text(encoding="utf-8"))
    siglip_text_sample = next(sample for sample in siglip_manifest["samples"] if sample["name"] == "texts")

    failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        print(("PASS  " if condition else "FAIL  ") + message)
        if not condition:
            failures.append(message)

    gemma_golden: dict[str, dict[str, np.ndarray]] = {}
    trace_keys = (
        ["text_embeddings_scaled", "text_ple"]
        + [f"text_layer_{index:02d}" for index in range(LAYER_COUNT)]
        + ["text_final_norm", "text_projected", "projected_tokens"]
    )
    # Every sample is mandatory. `text_sliding_window` is the only reference for the 512-token window.
    text_sample_names = ["text_raw", "text_query", "text_document", "text_zh", "text_batch", "text_sliding_window"]
    missing_samples = [name for name in text_sample_names if name not in gemma_samples]
    if missing_samples:
        raise SystemExit(
            f"{gemma_manifest_path} has no sample {', '.join(missing_samples)}; "
            "run native/tools/golden.py --model embeddinggemma2 again"
        )

    with tempfile.TemporaryDirectory(prefix="picurate-r2-") as temp_dir:
        temp = Path(temp_dir)
        for sample_name in text_sample_names:
            sample = gemma_samples[sample_name]
            golden_path = _resolve_golden_file(golden_root / "embeddinggemma2", sample["file"])
            with np.load(golden_path) as golden:
                golden_ids = golden["input_ids"].astype(np.int64)
                golden_mask = golden["attention_mask"].astype(np.int64)
                golden_trace = {key: golden[key].copy() for key in trace_keys}
                golden_raw = golden["final_raw"].astype(np.float64)
                golden_normalized = golden["final_normalized"].astype(np.float64)
            gemma_golden[sample_name] = {
                "input_ids": golden_ids,
                "attention_mask": golden_mask,
                "final_raw": golden_raw,
                "final_normalized": golden_normalized,
            }
            manifest = sample["manifest"]
            prompt = sample.get("prompt")
            texts = [(prompt + text) if prompt else text for text in manifest["inputs"]]
            sample_dir = temp / sample_name
            sample_dir.mkdir()
            input_file = sample_dir / "texts.json"
            input_file.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")

            tokens_out = sample_dir / "tokens.json"
            _run(
                [
                    str(binary),
                    "tokenize",
                    "--model-dir",
                    str(gemma_blob),
                    "--input-file",
                    str(input_file),
                    "--output",
                    str(tokens_out),
                ]
            )
            token_payload = json.loads(tokens_out.read_text(encoding="utf-8"))
            rust_ids = np.asarray(token_payload["input_ids"], dtype=np.int64)
            rust_mask = np.asarray(token_payload["attention_mask"], dtype=np.int64)
            check(
                rust_ids.shape == golden_ids.shape
                and rust_mask.shape == golden_mask.shape
                and np.array_equal(rust_ids, golden_ids)
                and np.array_equal(rust_mask, golden_mask),
                f"{sample_name}: tokenizer matches golden ids/mask {rust_ids.shape}",
            )

            dump_dir = sample_dir / "dump"
            raw_out = sample_dir / "raw.f32"
            started = time.perf_counter()
            _run(
                [
                    str(binary),
                    "encode",
                    "--model-dir",
                    str(gemma_blob),
                    "--isa",
                    args.isa,
                    "--input-file",
                    str(input_file),
                    "--output",
                    str(raw_out),
                    "--dump-dir",
                    str(dump_dir),
                ]
            )
            elapsed = time.perf_counter() - started
            trace_errors: list[tuple[str, float, float]] = []
            worst_trace = ("", 0.0, 0.0)
            # The engine removes padding before the forward pass, so a trace has values only at valid tokens.
            valid_tokens = golden_mask.astype(bool)
            for key in trace_keys:
                got = _read_raw_f32(dump_dir / f"{key}.f32", golden_trace[key].shape)
                max_abs, max_rel = _compare(got[valid_tokens], golden_trace[key][valid_tokens])
                trace_errors.append((key, max_abs, max_rel))
                if max_rel > worst_trace[2]:
                    worst_trace = (key, max_abs, max_rel)
                if args.verbose:
                    print(f"      {key:24s} max_abs={max_abs:.3e} max_rel={max_rel:.3e}")
            check(
                all(max_rel <= MAX_REL_TARGET for _, _, max_rel in trace_errors),
                f"{sample_name}: per-layer/trace max rel <= {MAX_REL_TARGET:g} "
                f"(worst {worst_trace[0]}: {worst_trace[2]:.3e}, max_abs {worst_trace[1]:.3e}) [{elapsed:.2f}s]",
            )
            raw = _read_raw_f32(raw_out, golden_raw.shape).astype(np.float64)
            raw_abs, raw_rel = _compare(raw, golden_raw)
            normalized = raw / np.linalg.norm(raw, axis=1, keepdims=True)
            cosines = [float(np.dot(normalized[i], golden_normalized[i])) for i in range(normalized.shape[0])]
            check(
                min(cosines) >= MIN_COSINE_TARGET,
                f"{sample_name}: final embedding min cosine {min(cosines):.9f} >= {MIN_COSINE_TARGET:g} "
                f"(raw max_abs {raw_abs:.3e}, rel {raw_rel:.3e})",
            )

        # Deliberately include both prompt and no-prompt paths in the determinism repeat.
        raw_first = temp / "text_raw" / "raw.f32"
        raw_second = temp / "text_raw_second.f32"
        _run(
            [
                str(binary),
                "encode",
                "--model-dir",
                str(gemma_blob),
                "--isa",
                args.isa,
                "--input-file",
                str(temp / "text_raw" / "texts.json"),
                "--output",
                str(raw_second),
            ]
        )
        check(raw_first.read_bytes() == raw_second.read_bytes(), "EmbeddingGemma 2 repeat run is bitwise identical")
        # `text_batch` holds the `text_raw` input as its first row, right-padded next to a longer text.
        batch_first_row = (temp / "text_batch" / "raw.f32").read_bytes()[: len(raw_first.read_bytes())]
        check(batch_first_row == raw_first.read_bytes(), "EmbeddingGemma 2 padded batch row is bitwise identical to the text alone")

        # Broad tokenizer parity against the transformers tokenizer backend.
        corpus = mixed_corpus(args.tokenizer_strings)
        corpus_file = temp / "corpus.json"
        corpus_file.write_text(json.dumps(corpus, ensure_ascii=False), encoding="utf-8")
        corpus_out = temp / "corpus_tokens.json"
        _run(
            [
                str(binary),
                "tokenize",
                "--model-dir",
                str(gemma_blob),
                "--input-file",
                str(corpus_file),
                "--output",
                str(corpus_out),
            ],
            timeout=120,
        )
        payload = json.loads(corpus_out.read_text(encoding="utf-8"))
        rust_corpus_ids = payload["input_ids"]
        rust_corpus_mask = payload["attention_mask"]
        python_tokenizer = HFTokenizer.from_file(str(gemma_tokenizer))
        python_tokenizer.no_padding()
        python_tokenizer.no_truncation()
        reference_encodings = python_tokenizer.encode_batch(corpus, add_special_tokens=True)
        tokenizer_ok = len(rust_corpus_ids) == len(reference_encodings)
        if tokenizer_ok:
            for index, encoding in enumerate(reference_encodings):
                mask = rust_corpus_mask[index]
                valid = sum(1 for value in mask if value != 0)
                if valid != len(encoding.ids) or rust_corpus_ids[index][:valid] != encoding.ids:
                    tokenizer_ok = False
                    break
        check(
            tokenizer_ok,
            f"EmbeddingGemma 2 tokenizer matches Python tokenizers backend on {len(corpus)} mixed strings",
        )

        if not args.skip_api:
            siglip_golden_path = _resolve_golden_file(golden_root / "siglip2", siglip_text_sample["file"])
            with np.load(siglip_golden_path) as golden:
                siglip_golden = golden["final_normalized"].astype(np.float64)
            port = _free_port()
            base_url = f"http://127.0.0.1:{port}"
            server = subprocess.Popen(
                [
                    str(binary),
                    "serve",
                    "--embeddinggemma-dir",
                    str(gemma_blob),
                    "--siglip2-dir",
                    str(siglip_blob),
                    "--isa",
                    args.isa,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                ready = False
                deadline = time.monotonic() + 30.0
                while time.monotonic() < deadline:
                    if server.poll() is not None:
                        stdout, stderr = server.communicate()
                        raise RuntimeError(f"server exited early: stdout={stdout!r} stderr={stderr!r}")
                    try:
                        status, _ = _http_json("GET", base_url + "/health", timeout=1.0)
                        if status == 200:
                            ready = True
                            break
                    except Exception:
                        pass
                    time.sleep(0.1)
                if not ready:
                    raise RuntimeError("server did not become ready")
                check(True, "server /health is ready")

                status, body = _http_json("GET", base_url + "/v1/models")
                model_data = body.get("data") if isinstance(body, dict) else None
                models_by_id = (
                    {item.get("id"): item for item in model_data if isinstance(item, dict)} if isinstance(model_data, list) else {}
                )
                gemma_model = models_by_id.get("embeddinggemma-2", {})
                siglip_model = models_by_id.get("siglip2-so400m-patch16-naflex", {})
                siglip_extra = siglip_manifest.get("extra", {})
                check(
                    status == 200
                    and isinstance(body, dict)
                    and body.get("object") == "list"
                    and gemma_model.get("revision") == EMBEDDINGGEMMA2_REVISION
                    and gemma_model.get("dimensions") == GEMMA_DIMS
                    and gemma_model.get("tasks") == GEMMA_TASKS
                    and siglip_model.get("revision") == SIGLIP2_REVISION
                    and siglip_model.get("database_model_id") == SIGLIP_DATABASE_MODEL_ID
                    and siglip_model.get("dimensions") == [1152]
                    and siglip_model.get("patch_budget") == 1024
                    and abs(float(siglip_model.get("logit_scale", 0.0)) - float(siglip_extra["logit_scale"])) < 1e-6
                    and abs(float(siglip_model.get("logit_bias", 0.0)) - float(siglip_extra["logit_bias"])) < 1e-6,
                    "/v1/models reports both models and their metadata",
                )

                def post(label: str, payload: dict, model_id: str, count: int, dimensions: int, encoding: str = "float"):
                    status, body = _http_json("POST", base_url + "/v1/embeddings", payload)
                    vectors, errors, usage = _validate_embedding_response(
                        status,
                        body,
                        model_id=model_id,
                        count=count,
                        dimensions=dimensions,
                        encoding_format=encoding,
                    )
                    check(not errors, f"{label}: OpenAI response shape" + (f" ({'; '.join(errors)})" if errors else ""))
                    return vectors, usage

                vectors, usage = post(
                    "gemma raw text",
                    {"model": "embeddinggemma-2", "input": "king"},
                    "embeddinggemma-2",
                    1,
                    768,
                )
                gemma_raw_vectors = vectors
                _check_vectors(
                    vectors, gemma_golden["text_raw"]["final_normalized"], name="gemma raw text vs golden", check_vector=check
                )
                check(
                    usage.get("prompt_tokens") == int(gemma_golden["text_raw"]["attention_mask"].sum()),
                    "gemma raw text usage counts real tokens",
                )

                vectors, usage = post(
                    "gemma query prompt",
                    {"model": "embeddinggemma-2", "input": "What causes the northern lights?", "task": "query"},
                    "embeddinggemma-2",
                    1,
                    768,
                )
                _check_vectors(
                    vectors, gemma_golden["text_query"]["final_normalized"], name="gemma query prompt vs golden", check_vector=check
                )
                check(
                    usage.get("prompt_tokens") == int(gemma_golden["text_query"]["attention_mask"].sum()),
                    "gemma query prompt usage counts prompt tokens",
                )

                vectors, usage = post(
                    "gemma document prompt",
                    {
                        "model": "embeddinggemma-2",
                        "input": "The northern lights are caused by charged particles from the sun.",
                        "task": "document",
                    },
                    "embeddinggemma-2",
                    1,
                    768,
                )
                _check_vectors(
                    vectors,
                    gemma_golden["text_document"]["final_normalized"],
                    name="gemma document prompt vs golden",
                    check_vector=check,
                )
                check(
                    usage.get("prompt_tokens") == int(gemma_golden["text_document"]["attention_mask"].sum()),
                    "gemma document prompt usage counts prompt tokens",
                )

                document_text = "The northern lights are caused by charged particles from the sun."
                vector_title, _ = post(
                    "gemma document title",
                    {"model": "embeddinggemma-2", "input": document_text, "task": "document", "title": "Aurora"},
                    "embeddinggemma-2",
                    1,
                    768,
                )
                vector_literal, _ = post(
                    "gemma literal title prompt",
                    {"model": "embeddinggemma-2", "input": f"title: Aurora | text: {document_text}"},
                    "embeddinggemma-2",
                    1,
                    768,
                )
                check(
                    len(vector_title) == len(vector_literal) == 1
                    and float(np.abs(vector_title[0] - vector_literal[0]).max()) < 1e-7,
                    "document title builds the literal title prompt",
                )

                vectors, _ = post(
                    "gemma batch",
                    {"model": "embeddinggemma-2", "input": ["king", "What causes the northern lights?"]},
                    "embeddinggemma-2",
                    2,
                    768,
                )
                _check_vectors(
                    vectors, gemma_golden["text_batch"]["final_normalized"], name="gemma batch vs golden", check_vector=check
                )

                for dimensions in (512, 256, 128):
                    vectors, _ = post(
                        f"gemma dimensions {dimensions}",
                        {"model": "embeddinggemma-2", "input": "king", "dimensions": dimensions},
                        "embeddinggemma-2",
                        1,
                        dimensions,
                    )
                    raw = gemma_golden["text_raw"]["final_raw"][0]
                    prefix = raw[:dimensions]
                    expected = (prefix / np.linalg.norm(prefix)).reshape(1, dimensions)
                    _check_vectors(vectors, expected, name=f"gemma MRL {dimensions} vs golden raw", check_vector=check)

                vectors_base64, _ = post(
                    "gemma base64",
                    {"model": "embeddinggemma-2", "input": "king", "encoding_format": "base64"},
                    "embeddinggemma-2",
                    1,
                    768,
                    encoding="base64",
                )
                check(
                    len(vectors_base64) == 1 and float(np.abs(vectors_base64[0] - gemma_raw_vectors[0]).max()) < 1e-7,
                    "base64 encoding decodes to the same float embedding",
                )

                vectors, usage = post(
                    "siglip2 text",
                    {
                        "model": "siglip2-so400m-patch16-naflex",
                        "input": SIGLIP2_TEXTS[0],
                        "dimensions": 1152,
                    },
                    "siglip2-so400m-patch16-naflex",
                    1,
                    1152,
                )
                _check_vectors(
                    vectors,
                    siglip_golden[:1],
                    name="siglip2 text vs golden",
                    check_vector=check,
                )
                check(int(usage.get("prompt_tokens", 0)) > 0, "siglip2 usage counts real tokens")

                error_cases = [
                    (
                        "missing model",
                        {"input": "king"},
                        400,
                        None,
                    ),
                    (
                        "unknown model",
                        {"model": "not-a-model", "input": "king"},
                        404,
                        "model_not_found",
                    ),
                    (
                        "missing input",
                        {"model": "embeddinggemma-2"},
                        400,
                        None,
                    ),
                    (
                        "non-string input item",
                        {"model": "embeddinggemma-2", "input": [123]},
                        400,
                        None,
                    ),
                    (
                        "empty input array",
                        {"model": "embeddinggemma-2", "input": []},
                        400,
                        None,
                    ),
                    (
                        "invalid dimensions for gemma",
                        {"model": "embeddinggemma-2", "input": "king", "dimensions": 100},
                        400,
                        None,
                    ),
                    (
                        "invalid dimensions for siglip2",
                        {
                            "model": "siglip2-so400m-patch16-naflex",
                            "input": "king",
                            "dimensions": 768,
                        },
                        400,
                        None,
                    ),
                    (
                        "invalid task",
                        {"model": "embeddinggemma-2", "input": "king", "task": "not a task"},
                        400,
                        None,
                    ),
                    (
                        "title without document",
                        {"model": "embeddinggemma-2", "input": "king", "task": "query", "title": "x"},
                        400,
                        None,
                    ),
                    (
                        "title without task",
                        {"model": "embeddinggemma-2", "input": "king", "title": "x"},
                        400,
                        None,
                    ),
                    (
                        "task on siglip2",
                        {
                            "model": "siglip2-so400m-patch16-naflex",
                            "input": "king",
                            "task": "query",
                        },
                        400,
                        None,
                    ),
                    (
                        "title on siglip2",
                        {
                            "model": "siglip2-so400m-patch16-naflex",
                            "input": "king",
                            "title": "x",
                        },
                        400,
                        None,
                    ),
                    (
                        "invalid encoding",
                        {
                            "model": "embeddinggemma-2",
                            "input": "king",
                            "encoding_format": "hex",
                        },
                        400,
                        None,
                    ),
                ]
                for label, payload, expected_status, expected_code in error_cases:
                    status, body = _http_json("POST", base_url + "/v1/embeddings", payload, timeout=30)
                    error = body.get("error") if isinstance(body, dict) else None
                    ok = (
                        status == expected_status
                        and isinstance(error, dict)
                        and isinstance(error.get("message"), str)
                        and error.get("type") == ("server_error" if expected_status >= 500 else "invalid_request_error")
                        and (expected_code is None or error.get("code") == expected_code)
                    )
                    check(ok, f"validation {label}: HTTP {status}, code {error.get('code') if isinstance(error, dict) else None}")
                status, body = _http_json("GET", base_url + "/v1/not-a-route")
                error = body.get("error") if isinstance(body, dict) else None
                check(
                    status == 404 and isinstance(error, dict) and isinstance(error.get("message"), str),
                    "unknown route returns JSON 404",
                )
            finally:
                if server.poll() is None:
                    server.terminate()
                    try:
                        server.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        server.kill()
                        server.wait(timeout=10)
                if server.stdout:
                    server.stdout.close()
                if server.stderr:
                    server.stderr.close()

    if failures:
        print(f"R2 CHECK FAILED: {len(failures)} failure(s)")
        sys.exit(1)
    print("R2 CHECK PASSED")


if __name__ == "__main__":
    main()
