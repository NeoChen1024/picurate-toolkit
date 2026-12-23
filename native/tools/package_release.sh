#!/usr/bin/env bash
set -euo pipefail

# Package a standalone picurate-cpu Linux x86-64-v3 static release tarball and SHA256 checksum.
# Usage:
#   native/tools/package_release.sh [--binary <path>] [--version <ver>] [--out-dir <dir>]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NATIVE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_DIR="$(cd "${NATIVE_DIR}/.." && pwd)"

BINARY=""
VERSION=""
OUT_DIR="${NATIVE_DIR}/dist"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --binary)
            BINARY="$2"
            shift 2
            ;;
        --version)
            VERSION="$2"
            shift 2
            ;;
        --out-dir)
            OUT_DIR="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [--binary <path>] [--version <ver>] [--out-dir <dir>]" >&2
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

if [[ -z "${VERSION}" ]]; then
    VERSION="$(awk -F'"' '/^version = / { print $2; exit }' "${NATIVE_DIR}/Cargo.toml")"
fi

if [[ -z "${BINARY}" ]]; then
    TARGET="x86_64-unknown-linux-musl"
    echo "[package] building static ${TARGET} release binary..." >&2
    CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_RUSTFLAGS="-C target-cpu=x86-64-v3 -C target-feature=+crt-static" \
        cargo build --manifest-path "${NATIVE_DIR}/Cargo.toml" \
            --release --locked --target "${TARGET}" --bin picurate-cpu
    BINARY="${NATIVE_DIR}/target/${TARGET}/release/picurate-cpu"
fi

if [[ ! -f "${BINARY}" ]]; then
    echo "Binary not found: ${BINARY}" >&2
    exit 1
fi

ARCHIVE_STEM="picurate-cpu-${VERSION}-linux-x86_64-v3-static"
STAGE_ROOT="$(mktemp -d)"
trap 'rm -rf "${STAGE_ROOT}"' EXIT
STAGE_DIR="${STAGE_ROOT}/${ARCHIVE_STEM}"

mkdir -p "${STAGE_DIR}/deploy" "${OUT_DIR}"
cp "${BINARY}" "${STAGE_DIR}/picurate-cpu"
chmod 0755 "${STAGE_DIR}/picurate-cpu"
if command -v strip >/dev/null 2>&1; then
    strip "${STAGE_DIR}/picurate-cpu"
fi

cp "${REPO_DIR}/LICENSE" "${STAGE_DIR}/LICENSE"
cp "${NATIVE_DIR}/README.md" "${STAGE_DIR}/README.md"
cp "${NATIVE_DIR}/deploy/picurate-cpu.service" "${STAGE_DIR}/deploy/picurate-cpu.service"
cp "${NATIVE_DIR}/deploy/picurate-cpu.env.example" "${STAGE_DIR}/deploy/picurate-cpu.env.example"

ARCHIVE_PATH="${OUT_DIR}/${ARCHIVE_STEM}.tar.gz"
tar -C "${STAGE_ROOT}" -czf "${ARCHIVE_PATH}" "${ARCHIVE_STEM}"

(
    cd "${OUT_DIR}"
    sha256sum "${ARCHIVE_STEM}.tar.gz" > "${ARCHIVE_STEM}.tar.gz.sha256"
)

echo "[package] created ${ARCHIVE_PATH}" >&2
echo "[package] checksum: $(cat "${ARCHIVE_PATH}.sha256")" >&2
