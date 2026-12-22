#!/usr/bin/env bash
# AmpereXceed-Dense (`axd`) Linux Installer (x86_64 sm_80 / sm_86 Ampere)
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/wjsghk7664/AmpereXceed-Dense/main/scripts/install.sh | bash
# Optional env vars:
#   AXD_VERSION=v0.8.1               Install a specific release tag (default: latest)
#   AXD_INSTALL_DIR=/usr/local/bin   Destination directory (default: $HOME/.local/bin)
set -euo pipefail

REPO="${AXD_REPO:-wjsghk7664/AmpereXceed-Dense}"
VERSION="${AXD_VERSION:-latest}"
INSTALL_DIR="${AXD_INSTALL_DIR:-$HOME/.local/bin}"

OS="$(uname -s)"
if [[ "$OS" != "Linux" ]]; then
  echo "Error: install.sh supports Linux only (detected: $OS). On Windows, use scripts/install.ps1." >&2
  exit 1
fi

ARCH="$(uname -m)"
case "$ARCH" in
  x86_64|amd64)
    CANDIDATES=(
      "axd-linux-x86_64-sm80-sm86"
      "axd-linux-x86_64-sm80-sm86.tar.gz"
      "axd-linux-x86_64-sm86"
      "axd-linux-x86_64-sm86.tar.gz"
    )
    ;;
  *)
    echo "Error: unsupported CPU architecture '$ARCH' (expected x86_64)." >&2
    exit 1
    ;;
esac

if [[ "$VERSION" == "latest" ]]; then
  BASE_URL="https://github.com/${REPO}/releases/latest/download"
else
  BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "[axd] Fetching SHA256SUMS.txt (${VERSION}) from ${REPO}..."
curl -fL --retry 3 --retry-delay 2 "${BASE_URL}/SHA256SUMS.txt" -o "${TMP_DIR}/SHA256SUMS.txt"

ASSET=""
EXPECTED_SHA=""
for cand in "${CANDIDATES[@]}"; do
  sha="$(awk -v f="$cand" '$2 == f || $2 == ("*" f) || $2 == ("./" f) { print tolower($1); exit }' "${TMP_DIR}/SHA256SUMS.txt")"
  if [[ -n "$sha" ]]; then
    ASSET="$cand"
    EXPECTED_SHA="$sha"
    break
  fi
done

if [[ -z "$ASSET" || -z "$EXPECTED_SHA" ]]; then
  echo "Error: could not find a matching Linux x86_64 release asset in SHA256SUMS.txt" >&2
  echo "  checked: ${CANDIDATES[*]}" >&2
  exit 1
fi

echo "[axd] Downloading ${ASSET} (${VERSION}) from ${REPO}..."
curl -fL --retry 3 --retry-delay 2 "${BASE_URL}/${ASSET}" -o "${TMP_DIR}/${ASSET}"

if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL_SHA="$(sha256sum "${TMP_DIR}/${ASSET}" | awk '{print tolower($1)}')"
elif command -v shasum >/dev/null 2>&1; then
  ACTUAL_SHA="$(shasum -a 256 "${TMP_DIR}/${ASSET}" | awk '{print tolower($1)}')"
else
  echo "Error: neither sha256sum nor shasum is installed; cannot verify checksum." >&2
  exit 1
fi

if [[ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]]; then
  echo "Error: SHA-256 mismatch for ${ASSET}!" >&2
  echo "  expected: ${EXPECTED_SHA}" >&2
  echo "  actual  : ${ACTUAL_SHA}" >&2
  exit 1
fi
echo "[axd] SHA-256 verified (${ACTUAL_SHA:0:16}...)"

BIN_SRC="${TMP_DIR}/${ASSET}"
if [[ "$ASSET" == *.tar.gz ]]; then
  EXTRACT_DIR="${TMP_DIR}/extract"
  mkdir -p "$EXTRACT_DIR"
  tar -xzf "${TMP_DIR}/${ASSET}" -C "$EXTRACT_DIR"
  BIN_SRC="$(find "$EXTRACT_DIR" -type f \( -name "axd" -o -name "axd-linux-*" \) | head -n 1)"
  if [[ -z "$BIN_SRC" ]]; then
    echo "Error: archive ${ASSET} did not contain an axd binary." >&2
    exit 1
  fi
fi

mkdir -p "$INSTALL_DIR"
install -m 0755 "$BIN_SRC" "${INSTALL_DIR}/axd"

echo "[axd] Installed to ${INSTALL_DIR}/axd"
"${INSTALL_DIR}/axd" --version || true

case ":$PATH:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    echo ""
    echo "Add ${INSTALL_DIR} to your PATH:"
    echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
    ;;
esac

echo ""
echo "Quick Start:"
echo "  axd probe"
echo "  axd pull hf:<org>/<repo>"
echo "  axd serve"
