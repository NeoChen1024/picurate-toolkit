#!/usr/bin/env python3
"""Generate Hugging Face Model Cards and publish packed ``picurate-cpu`` model directories.

Supports the A1 repository layout:
- One Hugging Face model repo per upstream model family.
- ``main`` branch holds the W8A8 INT8 packed model (default).
- ``fp32`` branch holds the FP32 packed reference model.

Defaults to ``--dry-run`` (offline, no writes to the model directory and no network calls).
Pass ``--upload --repo-id <namespace/repo>`` to create one atomic Hugging Face Hub commit.
"""

from __future__ import annotations

import argparse
import getpass
import json
import re
import socket
import sys
from pathlib import Path
from typing import Any

# Files uploaded from a packed model directory; everything else (such as scratch logs) is ignored.
ALLOWED_MODEL_FILES: tuple[str, ...] = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "embeddinggemma2": {
        "display_name": "EmbeddingGemma 2 (Multimodal: Text, Vision, Audio)",
        "default_slug": "embeddinggemma-2-picurate",
        "serve_flag": "--embeddinggemma-dir",
        "bench_flag": "--embeddinggemma-dir",
        "api_model": "embeddinggemma-2",
        "api_endpoint": "/v1/embeddings",
        "pipeline_tag": "feature-extraction",
        "extra_tags": ["embeddings", "multimodal", "gemma"],
        "upstream_author": "Google",
    },
    "embeddinggemma2_text": {
        "display_name": "EmbeddingGemma 2 (Text-Only)",
        "default_slug": "embeddinggemma-2-text-picurate",
        "serve_flag": "--embeddinggemma-dir",
        "bench_flag": "--embeddinggemma-dir",
        "api_model": "embeddinggemma-2",
        "api_endpoint": "/v1/embeddings",
        "pipeline_tag": "feature-extraction",
        "extra_tags": ["embeddings", "text-embeddings", "gemma"],
        "upstream_author": "Google",
    },
    "siglip2": {
        "display_name": "SigLIP 2 SO400M Patch16 NaFlex (Vision + Text)",
        "default_slug": "siglip2-so400m-patch16-naflex-picurate",
        "serve_flag": "--siglip2-dir",
        "bench_flag": "--siglip2-dir",
        "api_model": "siglip2-so400m-patch16-naflex",
        "api_endpoint": "/v1/embeddings",
        "pipeline_tag": "feature-extraction",
        "extra_tags": ["embeddings", "vision", "siglip2", "naflex"],
        "upstream_author": "Google",
    },
    "siglip2_text": {
        "display_name": "SigLIP 2 SO400M Patch16 NaFlex (Text-Only)",
        "default_slug": "siglip2-so400m-patch16-naflex-text-picurate",
        "serve_flag": "--siglip2-dir",
        "bench_flag": "--siglip2-dir",
        "api_model": "siglip2-so400m-patch16-naflex",
        "api_endpoint": "/v1/embeddings",
        "pipeline_tag": "feature-extraction",
        "extra_tags": ["embeddings", "text-embeddings", "siglip2"],
        "upstream_author": "Google",
    },
    "pixai_tagger": {
        "display_name": "PixAI Tagger v1.0 (ViTDet Danbooru Tagger)",
        "default_slug": "pixai-tagger-v1.0-picurate",
        "serve_flag": "--tagger-dir",
        "bench_flag": None,
        "api_model": "pixai-tagger-v1.0",
        "api_endpoint": "/v1/tag",
        "pipeline_tag": "image-classification",
        "extra_tags": ["danbooru", "anime", "tagging", "vitdet"],
        "upstream_author": "PixAI Labs",
    },
}

_LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("unix home path", re.compile(r"(?:/home/|/Users/)[A-Za-z0-9._-]+")),
    ("windows user path", re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._-]+")),
    ("local storage pool path", re.compile(r"/pool/[A-Za-z0-9._/-]+")),
    ("local .lan hostname", re.compile(r"\b[A-Za-z0-9-]+\.lan\b", re.IGNORECASE)),
    (
        "RFC1918 IPv4",
        re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"),
    ),
)


def _format_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024 * 1024:
        return f"{num_bytes / (1024**3):.2f} GiB"
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024**2):.1f} MiB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KiB"
    return f"{num_bytes} B"


def _extract_hf_dataset_ids(datasets_meta: dict[str, Any]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for key in ("images", "texts", "audios"):
        val = datasets_meta.get(key)
        if not isinstance(val, list):
            continue
        for entry in val:
            if not isinstance(entry, str):
                continue
            repo = entry.split("@", 1)[0].split("(", 1)[0].strip()
            if "/" in repo and repo not in seen:
                seen.add(repo)
                ordered.append(repo)
    return ordered


def _format_dataset_source(val: Any) -> str:
    if isinstance(val, str):
        if val == "local_image_dir":
            return "local image collection"
        return val
    if isinstance(val, list):
        return ", ".join(str(x) for x in val) if val else "none"
    return "none"


def inspect_model_dir(model_dir: Path) -> tuple[dict[str, Any], list[Path]]:
    config_path = model_dir / "config.json"
    weights_path = model_dir / "model.safetensors"
    if not config_path.is_file():
        raise SystemExit(f"error: {config_path} does not exist")
    if not weights_path.is_file():
        raise SystemExit(f"error: {weights_path} does not exist")

    with config_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    if meta.get("format") != 1:
        raise SystemExit(f"error: unsupported config.json format {meta.get('format')!r} (expected 1)")
    model_key = meta.get("model")
    if model_key not in MODEL_SPECS:
        raise SystemExit(f"error: unsupported model {model_key!r}; expected one of {sorted(MODEL_SPECS)}")
    precision = meta.get("precision")
    if precision not in ("fp32", "w8a8"):
        raise SystemExit(f"error: unsupported precision {precision!r} (expected 'fp32' or 'w8a8')")

    files: list[Path] = []
    for name in ALLOWED_MODEL_FILES:
        path = model_dir / name
        if path.is_file():
            files.append(path)
    return meta, files


def scan_for_privacy_leaks(text: str, *, label: str) -> list[str]:
    findings: list[str] = []
    for kind, pattern in _LEAK_PATTERNS:
        for match in pattern.finditer(text):
            findings.append(f"{label}: matched {kind}: {match.group(0)!r}")

    # Check dynamic local username and hostname without hardcoding them in source.
    user = getpass.getuser()
    if len(user) >= 4:
        user_pat = re.compile(rf"(?:/|\b){re.escape(user)}(?:/|\b)")
        for match in user_pat.finditer(text):
            findings.append(f"{label}: matched local username: {match.group(0)!r}")
    host = socket.gethostname().split(".", 1)[0]
    if len(host) >= 4 and host.lower() not in ("localhost", "linux", "runner", "build"):
        host_pat = re.compile(rf"\b{re.escape(host)}\b", re.IGNORECASE)
        for match in host_pat.finditer(text):
            findings.append(f"{label}: matched local hostname: {match.group(0)!r}")
    return findings


def render_model_card(
    meta: dict[str, Any],
    files: list[Path],
    *,
    repo_id: str,
    revision: str,
    license_id: str,
) -> str:
    model_key: str = meta["model"]
    spec = MODEL_SPECS[model_key]
    precision: str = meta["precision"]
    upstream_repo: str = meta.get("repo") or "unknown"
    upstream_rev: str = meta.get("revision") or "unknown"
    extra: dict[str, Any] = meta.get("extra") or {}
    quant: dict[str, Any] | None = extra.get("quantization") if isinstance(extra.get("quantization"), dict) else None

    total_bytes = sum(p.stat().st_size for p in files)
    is_w8a8 = precision == "w8a8"

    tags = [
        "picurate-cpu",
        "cpu",
        "avx2",
        "avx512",
        "vnni",
        "safetensors",
        precision,
        *spec["extra_tags"],
    ]
    if is_w8a8:
        tags.extend(["quantized", "smoothquant", "gptq", "int8"])

    hf_datasets = _extract_hf_dataset_ids(quant.get("datasets", {})) if quant else []

    lines: list[str] = ["---"]
    lines.append(f"license: {license_id}")
    if upstream_repo != "unknown":
        lines.append(f"base_model: {upstream_repo}")
        if is_w8a8:
            # Hugging Face Hub only accepts quantized/finetune/adapter/merge for base_model_relation;
            # omit the field on the fp32 branch rather than emitting an invalid enum value.
            lines.append("base_model_relation: quantized")
    lines.append(f"pipeline_tag: {spec['pipeline_tag']}")
    lines.append("library_name: picurate-cpu")
    if hf_datasets:
        lines.append("datasets:")
        for ds in hf_datasets:
            lines.append(f"  - {ds}")
    lines.append("tags:")
    for tag in tags:
        lines.append(f"  - {tag}")
    lines.append("---")
    lines.append("")

    prec_label = "W8A8 INT8" if is_w8a8 else "FP32"
    lines.append(f"# {spec['display_name']} ({prec_label}, `picurate-cpu`)")
    lines.append("")
    lines.append(
        f"This repository branch (`{revision}`) contains a pre-packed `{precision}` build of "
        f"`{upstream_repo}` (upstream commit `{upstream_rev}`) for the `picurate-cpu` native x86-64 CPU inference engine."
    )
    lines.append("")

    lines.append("## Branch Layout")
    lines.append("")
    lines.append("| Branch | Precision | Description |")
    lines.append("| --- | --- | --- |")
    lines.append("| `main` | `w8a8` | SmoothQuant + pre-norm folding + weight clipping + GPTQ INT8 weights (default). |")
    lines.append("| `fp32` | `fp32` | Packed FP32 reference weights for accuracy verification and FP32 inference. |")
    lines.append("")

    lines.append("## Files")
    lines.append("")
    lines.append("| File | Size |")
    lines.append("| --- | --- |")
    for path in files:
        lines.append(f"| `{path.name}` | {_format_size(path.stat().st_size)} |")
    lines.append(f"| **Total** | **{_format_size(total_bytes)}** |")
    lines.append("")

    if is_w8a8 and quant:
        lines.append("## Quantization and Holdout Verification")
        lines.append("")
        scheme = quant.get("scheme", "w8a8")
        solver = quant.get("solver") or {}
        ds_meta = quant.get("datasets") or {}
        lines.append(
            f"- **Scheme**: `{scheme}` (per-row symmetric INT8 weights, dynamic per-token asymmetric uint8/int8 activations)."
        )
        if solver:
            folded = solver.get("prenorm_folded_groups")
            explicit = solver.get("explicit_smooth_groups")
            gptq_rows = solver.get("gptq_rows_improved")
            total_rows = solver.get("total_rows")
            if folded is not None and explicit is not None:
                lines.append(f"- **SmoothQuant folding**: {folded} pre-norm folded groups, {explicit} explicit smooth groups.")
            if gptq_rows is not None and total_rows is not None:
                pct = (100.0 * gptq_rows / total_rows) if total_rows else 0.0
                lines.append(f"- **GPTQ + weight clipping**: {gptq_rows:,} / {total_rows:,} rows improved ({pct:.1f}%).")
        if ds_meta:
            parts: list[str] = []
            if ds_meta.get("calib_images"):
                parts.append(
                    f"{ds_meta['calib_images']} calibration + {ds_meta.get('val_images', 0)} holdout images ({_format_dataset_source(ds_meta.get('images'))})"
                )
            if ds_meta.get("calib_texts"):
                parts.append(
                    f"{ds_meta['calib_texts']} calibration + {ds_meta.get('val_texts', 0)} holdout texts ({_format_dataset_source(ds_meta.get('texts'))})"
                )
            if ds_meta.get("calib_audios"):
                parts.append(
                    f"{ds_meta['calib_audios']} calibration + {ds_meta.get('val_audios', 0)} holdout audios ({_format_dataset_source(ds_meta.get('audios'))})"
                )
            if parts:
                lines.append(f"- **Calibration data** (seed `{ds_meta.get('seed', 42)}`): {'; '.join(parts)}.")
        lines.append("")

        holdout = quant.get("holdout_verification") or {}
        cases = holdout.get("cases") or {}
        if cases:
            lines.append("### Cosine Similarity vs. Packed FP32")
            lines.append("")
            lines.append("| Holdout Case | Samples | Mean Cosine | Min Cosine |")
            lines.append("| --- | ---: | ---: | ---: |")
            for case_name, stats in cases.items():
                cnt = stats.get("count", 0)
                mean_c = stats.get("mean_cosine")
                min_c = stats.get("min_cosine")
                mean_s = f"{mean_c:.6f}" if isinstance(mean_c, (int, float)) else "n/a"
                min_s = f"{min_c:.6f}" if isinstance(min_c, (int, float)) else "n/a"
                lines.append(f"| `{case_name}` | {cnt} | {mean_s} | {min_s} |")
            lines.append("")

        tagger_holdout = quant.get("tagger_holdout")
        if isinstance(tagger_holdout, dict) and tagger_holdout:
            lines.append("### Danbooru Tag Parity on Disjoint Holdout")
            lines.append("")
            lines.append("| Metric | Value |")
            lines.append("| --- | ---: |")
            lines.append(f"| Tag F1 | {tagger_holdout.get('tag_f1', 0.0):.4f} |")
            lines.append(f"| Precision | {tagger_holdout.get('tag_precision', 0.0):.4f} |")
            lines.append(f"| Recall | {tagger_holdout.get('tag_recall', 0.0):.4f} |")
            lines.append(
                f"| TP / FP / FN | {tagger_holdout.get('tp', 0)} / {tagger_holdout.get('fp', 0)} / {tagger_holdout.get('fn', 0)} |"
            )
            lines.append(f"| Mean abs prob diff | {tagger_holdout.get('prob_mean_abs_diff', 0.0):.6f} |")
            lines.append(f"| Max abs prob diff | {tagger_holdout.get('prob_max_abs_diff', 0.0):.6f} |")
            lines.append("")

    lines.append("## Usage")
    lines.append("")
    lines.append(
        "Install `picurate-cpu` (pre-built binaries or source) from "
        "[picurate-toolkit](https://github.com/NeoChen1024/picurate-toolkit) "
        "(see [Releases](https://github.com/NeoChen1024/picurate-toolkit/releases)). "
        "`picurate-cpu` stays offline and reads model directories from local disk. "
        "Download this branch with the Hugging Face CLI:"
    )
    lines.append("")
    local_dir = f"./models/{spec['default_slug']}" + (f"-{revision}" if revision != "main" else "")
    rev_flag = "" if revision == "main" else f" --revision {revision}"
    lines.append("```bash")
    lines.append(f"hf download {repo_id}{rev_flag} --local-dir {local_dir}")
    lines.append("```")
    lines.append("")
    lines.append("Start the HTTP / Unix-socket inference server:")
    lines.append("")
    lines.append("```bash")
    lines.append(f"picurate-cpu serve {spec['serve_flag']} {local_dir} --host 127.0.0.1 --port 8787")
    lines.append("```")
    lines.append("")
    if model_key == "pixai_tagger":
        lines.append("Use with `picurate tag` (zero PyTorch required):")
        lines.append("")
        lines.append("```bash")
        lines.append(f"picurate tag run ./images --native-model-dir {local_dir}")
        lines.append("# Or talk to a running daemon:")
        lines.append("picurate tag run ./images --native-endpoint http://127.0.0.1:8787")
        lines.append("```")
        lines.append("")
    elif spec["bench_flag"]:
        lines.append("Benchmark on the local CPU:")
        lines.append("")
        lines.append("```bash")
        lines.append(f"picurate-cpu bench {spec['bench_flag']} {local_dir}")
        lines.append("```")
        lines.append("")

    lines.append("## Attribution and License")
    lines.append("")
    lines.append(
        f"- **Upstream model**: `{upstream_repo}` by {spec['upstream_author']} (revision `{upstream_rev}`), "
        f"licensed under `{license_id}`."
    )
    lines.append(f"- **Repackaged weights and metadata**: distributed under `{license_id}`.")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a Hugging Face Model Card and optionally upload a packed picurate-cpu model directory.",
    )
    parser.add_argument("model_dir", type=Path, help="Path to a packed picurate-cpu model directory.")
    parser.add_argument(
        "--repo-id",
        default=None,
        help="Target Hugging Face repo ID (<namespace>/<repo>). Defaults to <namespace>/<default-slug> in dry-run.",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Target Hub branch. Defaults to 'main' for w8a8 and 'fp32' for fp32.",
    )
    parser.add_argument(
        "--license",
        dest="license_id",
        default="apache-2.0",
        help="SPDX license identifier for the Model Card (default: apache-2.0).",
    )
    parser.add_argument(
        "--output-card",
        type=Path,
        default=None,
        help="Write the generated README.md Model Card to this path.",
    )
    parser.add_argument(
        "--print-card",
        action="store_true",
        help="Print the generated README.md Model Card to stdout.",
    )
    parser.add_argument(
        "--allow-branch-mismatch",
        action="store_true",
        help="Allow uploading w8a8 to a non-main branch or fp32 to main.",
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Upload model files and generated README.md to Hugging Face Hub in one atomic commit.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the target Hugging Face repository as private when it does not exist yet.",
    )
    parser.add_argument(
        "--commit-message",
        default=None,
        help="Custom Hugging Face commit message for --upload.",
    )
    args = parser.parse_args(argv)

    model_dir = args.model_dir.resolve()
    meta, files = inspect_model_dir(model_dir)
    model_key = meta["model"]
    precision = meta["precision"]
    spec = MODEL_SPECS[model_key]

    default_revision = "main" if precision == "w8a8" else "fp32"
    revision = args.revision or default_revision
    if not args.allow_branch_mismatch:
        if precision == "fp32" and revision == "main":
            raise SystemExit(
                "error: refusing to target branch 'main' for an fp32 model (A1 layout puts fp32 on branch 'fp32'); "
                "pass --revision fp32 or --allow-branch-mismatch"
            )
        if precision == "w8a8" and revision == "fp32":
            raise SystemExit(
                "error: refusing to target branch 'fp32' for a w8a8 model; pass --revision main or --allow-branch-mismatch"
            )

    repo_id = args.repo_id or f"<your-namespace>/{spec['default_slug']}"
    if args.upload and (not args.repo_id or "/" not in args.repo_id or "<" in args.repo_id):
        raise SystemExit("error: --upload requires a valid --repo-id <namespace>/<repo>")

    card = render_model_card(meta, files, repo_id=repo_id, revision=revision, license_id=args.license_id)

    # Privacy check on both generated README.md and config.json before writing or uploading.
    config_text = (model_dir / "config.json").read_text(encoding="utf-8")
    leaks = scan_for_privacy_leaks(card, label="README.md") + scan_for_privacy_leaks(config_text, label="config.json")
    if leaks:
        print("PRIVACY CHECK FAILED (refusing to publish):", file=sys.stderr)
        for item in leaks:
            print(f"  - {item}", file=sys.stderr)
        return 2

    total_bytes = sum(p.stat().st_size for p in files) + len(card.encode("utf-8"))
    print(f"Model:      {model_key} ({precision})", file=sys.stderr)
    print(f"Upstream:   {meta.get('repo')} @ {meta.get('revision')}", file=sys.stderr)
    print(f"Target:     {repo_id} (branch: {revision})", file=sys.stderr)
    print(f"Files:      {', '.join(p.name for p in files)}, README.md ({_format_size(total_bytes)} total)", file=sys.stderr)
    print("Privacy:    OK (no home paths, local hostnames, or RFC1918 IPs detected)", file=sys.stderr)

    if args.output_card is not None:
        args.output_card.parent.mkdir(parents=True, exist_ok=True)
        args.output_card.write_text(card, encoding="utf-8")
        print(f"Wrote card: {args.output_card}", file=sys.stderr)

    if args.print_card:
        sys.stdout.write(card)

    if not args.upload:
        print("Mode:       dry-run (pass --upload --repo-id <ns/repo> to publish)", file=sys.stderr)
        return 0

    try:
        from huggingface_hub import CommitOperationAdd, HfApi
    except ImportError as exc:
        raise SystemExit(f"error: huggingface_hub is required for --upload ({exc})") from exc

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=args.private)
    if revision != "main":
        api.create_branch(repo_id=repo_id, branch=revision, repo_type="model", exist_ok=True)

    operations = [CommitOperationAdd(path_in_repo=path.name, path_or_fileobj=str(path)) for path in files]
    operations.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card.encode("utf-8")))
    commit_msg = args.commit_message or f"Upload {model_key} ({precision}) packed for picurate-cpu"

    print(f"Uploading {len(operations)} files to {repo_id}@{revision}...", file=sys.stderr)
    info = api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        revision=revision,
        operations=operations,
        commit_message=commit_msg,
    )
    print(f"Published:  {info.commit_url}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
