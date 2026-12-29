#!/usr/bin/env bash
set -euo pipefail

# Standalone macOS installer for Skydive release bundles.
# Downloads the latest release bundle (or installs from --from-local-zip),
# verifies SHA-256, installs Skydive.app atomically, applies persistent local
# code signing if ad-hoc signed, links the `skydive` CLI, downloads default
# local models (Whisper Large v3 Turbo ANE + Qwen3-1.7B-4bit Metal+ANE),
# installs the LaunchAgent, and launches Skydive.

VERSION="latest"
REPO="${SKYDIVE_GITHUB_REPO:-F-Stuckmann/skydive}"
if [[ -w "/Applications" ]]; then
  INSTALL_DIR="/Applications"
else
  INSTALL_DIR="${HOME}/Applications"
fi
FROM_LOCAL_ZIP=""
SKIP_MODELS="0"
LOW_MEMORY="0"
INSTALL_LAUNCH_AGENT="1"
LAUNCH_APP="1"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version)
      VERSION="$2"
      shift 2
      ;;
    --repo)
      REPO="$2"
      shift 2
      ;;
    --install-dir)
      INSTALL_DIR="$2"
      shift 2
      ;;
    --from-local-zip)
      FROM_LOCAL_ZIP="$2"
      shift 2
      ;;
    --skip-models)
      SKIP_MODELS="1"
      shift
      ;;
    --low-memory)
      LOW_MEMORY="1"
      shift
      ;;
    --no-launch-agent)
      INSTALL_LAUNCH_AGENT="0"
      shift
      ;;
    --no-launch)
      LAUNCH_APP="0"
      shift
      ;;
    -h|--help)
      cat <<USAGE
Usage: install.sh [options]
  --version <tag|latest>    GitHub release tag to install (default: latest)
  --repo <owner/repo>       GitHub repository (default: F-Stuckmann/skydive)
  --install-dir <dir>       Install destination (default: /Applications if writable else ~/Applications)
  --from-local-zip <path>   Install offline from a local Skydive-*.zip release bundle
  --low-memory              Enable ≤ 4 GB Low-Memory Mode (skips 1.6 GB Large-v3 verifier download)
  --skip-models             Skip downloading default Whisper ANE & Qwen3-1.7B-4bit models
  --no-launch-agent         Do not register com.skydive.macos LaunchAgent
  --no-launch               Do not launch Skydive.app after installation
USAGE
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

TMP_DIR="$(mktemp -d /tmp/skydive-install-XXXXXX)"
trap 'rm -rf "${TMP_DIR}"' EXIT

if [[ -n "${FROM_LOCAL_ZIP}" ]]; then
  if [[ ! -f "${FROM_LOCAL_ZIP}" ]]; then
    echo "Local release zip not found: ${FROM_LOCAL_ZIP}" >&2
    exit 1
  fi
  ZIP_PATH="${FROM_LOCAL_ZIP}"
  echo "Installing Skydive from local bundle: ${ZIP_PATH}"
else
  if [[ "${VERSION}" == "latest" ]]; then
    API_URL="https://api.github.com/repos/${REPO}/releases/latest"
  else
    TAG="${VERSION}"
    [[ "${TAG}" == v* ]] || TAG="v${TAG}"
    API_URL="https://api.github.com/repos/${REPO}/releases/tags/${TAG}"
  fi

  echo "Fetching release metadata from ${API_URL}..."
  RELEASE_JSON="$(curl -fsSL -H "Accept: application/vnd.github+json" "${API_URL}")"

  ZIP_INFO="$(RELEASE_JSON="${RELEASE_JSON}" python3 - <<'PY'
import json, os, sys
data = json.loads(os.environ["RELEASE_JSON"])
assets = data.get("assets", [])
zips = [a for a in assets if a["name"].lower().endswith(".zip") and "skydive" in a["name"].lower() and "macos" in a["name"].lower()]
target = next((a for a in zips if "arm64" in a["name"].lower()), zips[0] if zips else None)
if not target:
    sys.exit("No macOS .zip release asset found")
sums = next((a for a in assets if a["name"].upper() == "SHA256SUMS.TXT"), None)
print(target["name"])
print(target["browser_download_url"])
print(sums["browser_download_url"] if sums else "")
PY
)"
  ZIP_NAME="$(echo "${ZIP_INFO}" | sed -n '1p')"
  ZIP_URL="$(echo "${ZIP_INFO}" | sed -n '2p')"
  SUMS_URL="$(echo "${ZIP_INFO}" | sed -n '3p')"

  ZIP_PATH="${TMP_DIR}/${ZIP_NAME}"
  echo "Downloading ${ZIP_NAME}..."
  curl -fL --progress-bar -o "${ZIP_PATH}" "${ZIP_URL}"

  if [[ -n "${SUMS_URL}" ]]; then
    SUMS_PATH="${TMP_DIR}/SHA256SUMS.txt"
    echo "Verifying SHA-256 checksum..."
    curl -fsSL -o "${SUMS_PATH}" "${SUMS_URL}"
    EXPECTED_HASH="$(awk -v name="${ZIP_NAME}" '$2 == name || $2 == "*" name { print $1; exit }' "${SUMS_PATH}")"
    if [[ -n "${EXPECTED_HASH}" ]]; then
      ACTUAL_HASH="$(shasum -a 256 "${ZIP_PATH}" | awk '{ print $1 }')"
      if [[ "${EXPECTED_HASH}" != "${ACTUAL_HASH}" ]]; then
        echo "Checksum mismatch for ${ZIP_NAME}! Expected ${EXPECTED_HASH}, got ${ACTUAL_HASH}" >&2
        exit 1
      fi
      echo "Checksum OK (${ACTUAL_HASH})"
    fi
  fi
fi

EXTRACT_DIR="${TMP_DIR}/extracted"
mkdir -p "${EXTRACT_DIR}"
echo "Extracting Skydive.app..."
ditto -x -k "${ZIP_PATH}" "${EXTRACT_DIR}"

STAGED_APP="${EXTRACT_DIR}/Skydive.app"
if [[ ! -x "${STAGED_APP}/Contents/MacOS/skydive-app" ]]; then
  echo "Extracted archive does not contain a valid Skydive.app bundle" >&2
  exit 1
fi

mkdir -p "${INSTALL_DIR}"
TARGET_APP="${INSTALL_DIR}/Skydive.app"
BACKUP_APP="${TMP_DIR}/Skydive.app.bak"

echo "Installing to ${TARGET_APP}..."
if [[ -e "${TARGET_APP}" ]]; then
  mv "${TARGET_APP}" "${BACKUP_APP}"
fi
if ! mv "${STAGED_APP}" "${TARGET_APP}"; then
  if [[ -e "${BACKUP_APP}" ]]; then
    mv "${BACKUP_APP}" "${TARGET_APP}"
  fi
  echo "Failed to move Skydive.app into ${INSTALL_DIR}" >&2
  exit 1
fi

xattr -dr com.apple.quarantine "${TARGET_APP}" 2>/dev/null || true

# Ensure persistent local code signing if ad-hoc signed so TCC permissions survive future updates.
CODESIGN_INFO="$(codesign -dvvv "${TARGET_APP}" 2>&1 || true)"
if echo "${CODESIGN_INFO}" | grep -Eq 'Signature=adhoc|TeamIdentifier=not set'; then
  ENSURE_SCRIPT="${TARGET_APP}/Contents/Resources/ensure_codesign_identity.sh"
  if [[ -x "${ENSURE_SCRIPT}" ]]; then
    CERT_SHA1="$("${ENSURE_SCRIPT}" || true)"
    if [[ -n "${CERT_SHA1}" ]]; then
      DESIGNATED_REQ="designated => identifier \"com.skydive.macos\" and certificate leaf = H\"${CERT_SHA1}\""
      if [[ -x "${TARGET_APP}/Contents/Helpers/qwen3_metal_single_encoder" ]]; then
        codesign --force --sign "${CERT_SHA1}" "${TARGET_APP}/Contents/Helpers/qwen3_metal_single_encoder" 2>/dev/null || true
      fi
      if [[ -x "${TARGET_APP}/Contents/MacOS/skydive" ]]; then
        codesign --force --sign "${CERT_SHA1}" "${TARGET_APP}/Contents/MacOS/skydive" 2>/dev/null || true
      fi
      codesign --force --deep \
        --sign "${CERT_SHA1}" \
        --identifier "com.skydive.macos" \
        --requirements "=${DESIGNATED_REQ}" \
        "${TARGET_APP}" 2>/dev/null || true
      echo "Applied persistent local code signing identity (${CERT_SHA1})"
    fi
  fi
fi

# Symlink `skydive` CLI into ~/.local/bin
CLI_BIN="${TARGET_APP}/Contents/MacOS/skydive"
if [[ -x "${CLI_BIN}" ]]; then
  mkdir -p "${HOME}/.local/bin"
  ln -sf "${CLI_BIN}" "${HOME}/.local/bin/skydive"
  echo "Linked CLI: ${HOME}/.local/bin/skydive -> ${CLI_BIN}"
fi

# Install LaunchAgent
if [[ "${INSTALL_LAUNCH_AGENT}" == "1" ]]; then
  LAUNCH_AGENTS_DIR="${HOME}/Library/LaunchAgents"
  LAUNCH_AGENT_LABEL="com.skydive.macos"
  LAUNCH_AGENT_PLIST="${LAUNCH_AGENTS_DIR}/${LAUNCH_AGENT_LABEL}.plist"
  LOG_DIR="${HOME}/.skydive/logs"
  mkdir -p "${LAUNCH_AGENTS_DIR}" "${LOG_DIR}"

  cat > "${LAUNCH_AGENT_PLIST}" <<LAUNCHPLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>${LAUNCH_AGENT_LABEL}</string>
  <key>ProgramArguments</key>
  <array>
    <string>${TARGET_APP}/Contents/MacOS/skydive-app</string>
  </array>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <dict>
    <key>SuccessfulExit</key>
    <false/>
  </dict>
  <key>AbandonProcessGroup</key>
  <true/>
  <key>ProcessType</key>
  <string>Interactive</string>
  <key>StandardOutPath</key>
  <string>${LOG_DIR}/launchd-stdout.log</string>
  <key>StandardErrorPath</key>
  <string>${LOG_DIR}/launchd-stderr.log</string>
</dict>
</plist>
LAUNCHPLIST
  echo "Installed LaunchAgent: ${LAUNCH_AGENT_PLIST}"
fi

# Persist low-memory mode if requested
if [[ "${LOW_MEMORY}" == "1" && -x "${CLI_BIN}" ]]; then
  echo "Enabling Low Memory Mode (≤ 4 GB RAM)..."
  "${CLI_BIN}" memory low
fi

# Download default local models (Whisper ANE + Qwen3-1.7B-4bit Metal+ANE)
if [[ "${SKIP_MODELS}" == "0" && -x "${CLI_BIN}" ]]; then
  if [[ "${LOW_MEMORY}" == "1" ]]; then
    echo "Downloading low-memory default models (Whisper Large v3 Turbo ANE + Qwen3-1.7B-4bit)..."
    "${CLI_BIN}" models download --low-memory
  else
    echo "Downloading default local models (Whisper ANE + Qwen3-1.7B-4bit)..."
    "${CLI_BIN}" models download --default
  fi
fi

if [[ "${LAUNCH_APP}" == "1" ]]; then
  echo "Launching Skydive..."
  open -n "${TARGET_APP}"
fi

echo "Skydive installation complete!"
