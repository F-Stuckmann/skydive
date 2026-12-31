#!/usr/bin/env bash
set -euo pipefail

# Standalone macOS installer for Skydive release bundles.
# Downloads the latest release bundle (or installs from --from-local-zip),
# verifies SHA-256, installs Skydive.app atomically, applies persistent local
# code signing if ad-hoc signed, links the `skydive` CLI, downloads default
# local models (Cohere Transcribe 2 Nano Pure-ANE + Qwen3-1.7B-4bit Metal+ANE + Supertonic 3 TTS ANE + Silero VAD v6.2),
# installs the LaunchAgent, and launches Skydive.

# Canonical single-install rule:
#   - Default destination is /Applications/Skydive.app when writable, else ~/Applications/Skydive.app.
#   - Local dev builds (`--local-dev` or `scripts/build_app_bundle.sh`) overwrite the GitHub package
#     at the canonical destination and remove any duplicate copy in the other Applications folder.
#   - GitHub installs also prune any duplicate copy in the other Applications folder.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VERSION="latest"
CHANNEL=""
EXPLICIT_CHANNEL="0"
REPO="${SKYDIVE_GITHUB_REPO:-F-Stuckmann/skydive}"
if [[ -w "/Applications" ]]; then
  INSTALL_DIR="/Applications"
else
  INSTALL_DIR="${HOME}/Applications"
fi
FROM_LOCAL_ZIP=""
LOCAL_DEV="0"
DEBUG_BUILD="0"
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
    --channel)
      CHANNEL="$2"
      EXPLICIT_CHANNEL="1"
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
    --local-dev)
      LOCAL_DEV="1"
      shift
      ;;
    --debug)
      DEBUG_BUILD="1"
      shift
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
  --version <tag|latest|nightly>  GitHub release tag to install (default: latest)
  --channel <releases|head>       Update channel to install and persist (releases | head | nightly)
  --repo <owner/repo>             GitHub repository (default: F-Stuckmann/skydive)
  --install-dir <dir>       Install destination (default: /Applications if writable else ~/Applications)
  --from-local-zip <path>   Install offline from a local Skydive-*.zip release bundle
  --local-dev               Build local checkout & overwrite canonical Skydive.app (prunes duplicates)
  --debug                   With --local-dev, build debug configuration instead of release
  --low-memory              Enable ≤ 4 GB Low-Memory Mode (Cohere 2 Nano Pure-ANE)
  --skip-models             Skip downloading default Cohere 2 Nano ANE, Qwen3-1.7B-4bit, Supertonic 3 TTS ANE & Silero VAD models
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

if [[ "${LOCAL_DEV}" == "1" ]]; then
  BUILD_DEV_SCRIPT="${SCRIPT_DIR}/build_app_bundle.sh"
  if [[ ! -x "${BUILD_DEV_SCRIPT}" ]]; then
    echo "--local-dev requires ${BUILD_DEV_SCRIPT}" >&2
    exit 1
  fi
  BUILD_DEV_ARGS=(--install-dir "${INSTALL_DIR}")
  if [[ "${DEBUG_BUILD}" == "1" ]]; then
    BUILD_DEV_ARGS+=(--debug)
  fi
  if [[ "${INSTALL_LAUNCH_AGENT}" == "0" ]]; then
    BUILD_DEV_ARGS+=(--no-launch-agent)
  fi
  if [[ "${LAUNCH_APP}" == "0" ]]; then
    BUILD_DEV_ARGS+=(--no-launch)
  fi
  echo "Installing local dev Skydive build (overwriting any GitHub package at ${INSTALL_DIR}/Skydive.app)..."
  exec "${BUILD_DEV_SCRIPT}" "${BUILD_DEV_ARGS[@]}"
fi

TMP_DIR="$(mktemp -d /tmp/skydive-install-XXXXXX)"
trap 'rm -rf "${TMP_DIR}"' EXIT

if [[ -n "${CHANNEL}" ]]; then
  CHANNEL_LOWER="$(echo "${CHANNEL}" | tr '[:upper:]' '[:lower:]')"
  case "${CHANNEL_LOWER}" in
    releases|release|stable)
      CHANNEL="releases"
      ;;
    head|nightly|git|main|master)
      CHANNEL="head"
      if [[ "${VERSION}" == "latest" ]]; then
        VERSION="nightly"
      fi
      ;;
    *)
      echo "Unknown channel '${CHANNEL}'. Expected: releases | head | nightly" >&2
      exit 1
      ;;
  esac
fi

VERSION_LOWER="$(echo "${VERSION}" | tr '[:upper:]' '[:lower:]')"
TAG=""
if [[ "${VERSION_LOWER}" == "nightly" || "${VERSION_LOWER}" == "head" ]]; then
  TAG="nightly"
  if [[ -z "${CHANNEL}" ]]; then
    CHANNEL="head"
  fi
fi

if [[ -n "${FROM_LOCAL_ZIP}" ]]; then
  if [[ ! -f "${FROM_LOCAL_ZIP}" ]]; then
    echo "Local release zip not found: ${FROM_LOCAL_ZIP}" >&2
    exit 1
  fi
  ZIP_PATH="${FROM_LOCAL_ZIP}"
  echo "Installing Skydive from local bundle: ${ZIP_PATH}"
else
  ZIP_NAME=""
  ZIP_URL=""
  SUMS_URL=""
  EXPECTED_HASH=""

  if [[ "${TAG}" == "nightly" ]]; then
    MANIFEST_URL="https://github.com/${REPO}/releases/download/nightly/nightly.json"
    echo "Fetching Head (Nightly) manifest from ${MANIFEST_URL}..."
    if MANIFEST_JSON="$(curl -fsSL -H "Cache-Control: no-cache" "${MANIFEST_URL}" 2>/dev/null)"; then
      ZIP_INFO="$(MANIFEST_JSON="${MANIFEST_JSON}" REPO="${REPO}" python3 - <<'PY'
import json, os, sys
data = json.loads(os.environ["MANIFEST_JSON"])
repo = os.environ["REPO"]
asset = (data.get("assetName") or "").strip()
if not asset:
    sys.exit(1)
tag = (data.get("tag") or "nightly").strip()
sha = (data.get("sha256") or "").strip().lower()
base = f"https://github.com/{repo}/releases/download/{tag}"
print(asset)
print(f"{base}/{asset}")
print(f"{base}/SHA256SUMS.txt")
print(sha)
PY
)" || true
      if [[ -n "${ZIP_INFO}" ]]; then
        ZIP_NAME="$(echo "${ZIP_INFO}" | sed -n '1p')"
        ZIP_URL="$(echo "${ZIP_INFO}" | sed -n '2p')"
        SUMS_URL="$(echo "${ZIP_INFO}" | sed -n '3p')"
        EXPECTED_HASH="$(echo "${ZIP_INFO}" | sed -n '4p')"
      fi
    fi
  else
    # Zero-auth public HTTPS resolution for Releases (avoids api.github.com rate limits)
    CANDIDATE_TAGS=()
    if [[ "${VERSION}" == "latest" ]]; then
      LATEST_URL="https://github.com/${REPO}/releases/latest"
      echo "Resolving latest release from ${LATEST_URL}..."
      REDIRECT_LOC="$(curl -fsSI -H "Cache-Control: no-cache" "${LATEST_URL}" 2>/dev/null | awk 'tolower($1)=="location:" { print $2 }' | tr -d '\r' | tail -n 1 || true)"
      if [[ "${REDIRECT_LOC}" == *"/releases/tag/"* ]]; then
        REDIRECT_TAG="${REDIRECT_LOC##*/releases/tag/}"
        REDIRECT_TAG="${REDIRECT_TAG%%/*}"
        REDIRECT_TAG="${REDIRECT_TAG%%\?*}"
        if [[ -n "${REDIRECT_TAG}" ]]; then
          CANDIDATE_TAGS+=("${REDIRECT_TAG}")
        fi
      fi
      ATOM_XML="$(curl -fsSL -H "Cache-Control: no-cache" "https://github.com/${REPO}/releases.atom" 2>/dev/null || true)"
      if [[ -n "${ATOM_XML}" ]]; then
        SORTED_TAGS=()
        while IFS= read -r atom_tag; do
          [[ -n "${atom_tag}" ]] && SORTED_TAGS+=("${atom_tag}")
        done < <(ATOM_XML="${ATOM_XML}" REDIRECT_TAG="${REDIRECT_TAG:-}" python3 - <<'PY'
import os, re
from urllib.parse import unquote
xml = os.environ["ATOM_XML"]
redirect_tag = os.environ.get("REDIRECT_TAG", "").strip()
tags = []
for m in re.finditer(r"/releases/tag/([^\"'<>/\s?#]+)", xml):
    t = unquote(m.group(1)).strip()
    if t and t not in tags:
        tags.append(t)
def parse_stable(tag):
    m = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)", tag)
    return tuple(int(g) for g in m.groups()) if m else None
stable = []
seen = set()
for t in ([redirect_tag] if redirect_tag else []) + tags:
    v = parse_stable(t)
    if v is not None and v not in seen:
        seen.add(v)
        stable.append((v, t))
stable.sort(key=lambda x: x[0], reverse=True)
ordered = [t for _, t in stable[:5]]
if redirect_tag and parse_stable(redirect_tag) is None and redirect_tag not in ordered:
    ordered.append(redirect_tag)
for t in ordered:
    print(t)
PY
)
        if [[ ${#SORTED_TAGS[@]} -gt 0 ]]; then
          CANDIDATE_TAGS=("${SORTED_TAGS[@]}")
        fi
      fi
    else
      EXPLICIT_TAG="${VERSION}"
      [[ "${EXPLICIT_TAG}" == v* ]] || EXPLICIT_TAG="v${EXPLICIT_TAG}"
      CANDIDATE_TAGS+=("${EXPLICIT_TAG}")
    fi

    for RESOLVED_TAG in "${CANDIDATE_TAGS[@]+"${CANDIDATE_TAGS[@]}"}"; do
      BASE_DL="https://github.com/${REPO}/releases/download/${RESOLVED_TAG}"
      SUMS_CANDIDATE="${BASE_DL}/SHA256SUMS.txt"
      if SUMS_CONTENT="$(curl -fsSL -H "Cache-Control: no-cache" "${SUMS_CANDIDATE}" 2>/dev/null)"; then
        ZIP_INFO="$(SUMS_CONTENT="${SUMS_CONTENT}" BASE_DL="${BASE_DL}" python3 - <<'PY'
import os, re, sys
content = os.environ["SUMS_CONTENT"]
base = os.environ["BASE_DL"]
entries = {}
for line in content.splitlines():
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    parts = re.split(r"\s+", line, maxsplit=1)
    if len(parts) != 2:
        continue
    h, name = parts[0].lower(), parts[1].lstrip("*").strip()
    if len(h) == 64 and all(c in "0123456789abcdef" for c in h):
        entries[name] = h
zips = [n for n in entries if n.lower().endswith(".zip") and "skydive" in n.lower() and "macos" in n.lower()]
target = next((n for n in zips if "arm64" in n.lower()), next((n for n in zips if "universal" in n.lower()), zips[0] if zips else None))
if not target:
    sys.exit(1)
print(target)
print(f"{base}/{target}")
print(f"{base}/SHA256SUMS.txt")
print(entries[target])
PY
)" || true
        if [[ -n "${ZIP_INFO}" ]]; then
          ZIP_NAME="$(echo "${ZIP_INFO}" | sed -n '1p')"
          ZIP_URL="$(echo "${ZIP_INFO}" | sed -n '2p')"
          SUMS_URL="$(echo "${ZIP_INFO}" | sed -n '3p')"
          EXPECTED_HASH="$(echo "${ZIP_INFO}" | sed -n '4p')"
          echo "Resolved release ${RESOLVED_TAG} via public HTTPS (${ZIP_NAME})"
          break
        fi
      fi
    done
  fi

  if [[ -z "${ZIP_URL}" ]]; then
    if [[ "${TAG}" == "nightly" ]]; then
      API_URL="https://api.github.com/repos/${REPO}/releases/tags/nightly"
    elif [[ "${VERSION}" == "latest" ]]; then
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
  fi

  ZIP_PATH="${TMP_DIR}/${ZIP_NAME}"
  echo "Downloading ${ZIP_NAME}..."
  curl -fL --progress-bar -o "${ZIP_PATH}" "${ZIP_URL}"

  if [[ -n "${EXPECTED_HASH}" && ${#EXPECTED_HASH} -eq 64 ]]; then
    echo "Verifying SHA-256 checksum..."
    ACTUAL_HASH="$(shasum -a 256 "${ZIP_PATH}" | awk '{ print $1 }')"
    if [[ "${EXPECTED_HASH}" != "${ACTUAL_HASH}" ]]; then
      echo "Checksum mismatch for ${ZIP_NAME}! Expected ${EXPECTED_HASH}, got ${ACTUAL_HASH}" >&2
      exit 1
    fi
    echo "Checksum OK (${ACTUAL_HASH})"
  elif [[ -n "${SUMS_URL}" ]]; then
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
BUNDLE_ID="com.skydive.macos"

# Strip quarantine and apply persistent local code signing on the staged bundle
# BEFORE swapping it into TARGET_APP so TCC permissions survive future updates.
xattr -dr com.apple.quarantine "${STAGED_APP}" 2>/dev/null || true

CODESIGN_INFO="$(codesign -dvvv "${STAGED_APP}" 2>&1 || true)"
if echo "${CODESIGN_INFO}" | grep -Eq 'Signature=adhoc|TeamIdentifier=not set'; then
  ENSURE_SCRIPT="${STAGED_APP}/Contents/Resources/ensure_codesign_identity.sh"
  if [[ -x "${ENSURE_SCRIPT}" ]]; then
    CERT_SHA1="$("${ENSURE_SCRIPT}" || true)"
    if [[ -n "${CERT_SHA1}" ]]; then
      DESIGNATED_REQ="designated => identifier \"${BUNDLE_ID}\" and certificate leaf = H\"${CERT_SHA1}\""
      if [[ -x "${STAGED_APP}/Contents/Helpers/qwen3_metal_single_encoder" ]]; then
        codesign --force --sign "${CERT_SHA1}" "${STAGED_APP}/Contents/Helpers/qwen3_metal_single_encoder" 2>/dev/null || true
      fi
      if [[ -x "${STAGED_APP}/Contents/MacOS/skydive" ]]; then
        codesign --force --sign "${CERT_SHA1}" "${STAGED_APP}/Contents/MacOS/skydive" 2>/dev/null || true
      fi
      if codesign --force --deep \
        --sign "${CERT_SHA1}" \
        --identifier "${BUNDLE_ID}" \
        --requirements "=${DESIGNATED_REQ}" \
        "${STAGED_APP}" && codesign --verify --deep --strict "${STAGED_APP}"; then
        echo "Applied persistent local code signing identity (${CERT_SHA1})"
      else
        echo "Warning: persistent local signing failed; continuing with staged signature" >&2
      fi
    fi
  fi
fi

OLD_DESIGNATED_REQ=""
if [[ -d "${TARGET_APP}" ]]; then
  OLD_DESIGNATED_REQ="$(codesign -dr - "${TARGET_APP}" 2>&1 | sed -n 's/^.*designated => //p' | head -n 1 || true)"
fi

# Stop any running Skydive instance before swapping to avoid duplicate instances or stale vnode caches.
UID_NUM="$(id -u)"
if launchctl print "gui/${UID_NUM}/${BUNDLE_ID}" >/dev/null 2>&1; then
  launchctl bootout "gui/${UID_NUM}/${BUNDLE_ID}" 2>/dev/null || true
fi
if pgrep -x skydive-app >/dev/null 2>&1; then
  pkill -x skydive-app 2>/dev/null || true
  for _ in $(seq 1 20); do
    if ! pgrep -x skydive-app >/dev/null 2>&1; then break; fi
    sleep 0.25
  done
fi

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

NEW_DESIGNATED_REQ="$(codesign -dr - "${TARGET_APP}" 2>&1 | sed -n 's/^.*designated => //p' | head -n 1 || true)"
if [[ -n "${OLD_DESIGNATED_REQ}" && -n "${NEW_DESIGNATED_REQ}" && "${OLD_DESIGNATED_REQ}" != "${NEW_DESIGNATED_REQ}" ]]; then
  echo "Code signing identity changed; resetting stale Accessibility TCC entry for ${BUNDLE_ID}..."
  /usr/bin/tccutil reset Accessibility "${BUNDLE_ID}" || true
  echo "Note: Re-enable Skydive in System Settings > Privacy & Security > Accessibility when prompted."
fi

for OTHER_APP in "/Applications/Skydive.app" "${HOME}/Applications/Skydive.app"; do
  if [[ "${OTHER_APP}" != "${TARGET_APP}" && -d "${OTHER_APP}" ]]; then
    rm -rf "${OTHER_APP}"
    echo "Removed duplicate Skydive.app at ${OTHER_APP} (canonical install: ${TARGET_APP})"
  fi
done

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

# Persist update channel when explicitly chosen or when installing nightly/head.
if [[ -n "${CHANNEL}" && ( "${EXPLICIT_CHANNEL}" == "1" || "${TAG}" == "nightly" ) ]]; then
  defaults write com.skydive.macos com.skydive.macos.updateChannel "${CHANNEL}"
  echo "Persisted update channel: ${CHANNEL}"
fi

# Download default local models (Cohere 2 Nano Pure-ANE + Qwen3-1.7B-4bit Metal+ANE + Supertonic 3 TTS ANE + Silero VAD)
if [[ "${SKIP_MODELS}" == "0" && -x "${CLI_BIN}" ]]; then
  if [[ "${LOW_MEMORY}" == "1" ]]; then
    echo "Downloading low-memory default models (Cohere 2 Nano Pure-ANE + Supertonic 3 TTS ANE + Silero VAD)..."
    "${CLI_BIN}" models download --low-memory
  else
    echo "Downloading default local models (Cohere 2 Nano Pure-ANE + Qwen3-1.7B-4bit + Supertonic 3 TTS ANE + Silero VAD)..."
    "${CLI_BIN}" models download --default
  fi
fi

if [[ "${LAUNCH_APP}" == "1" ]]; then
  echo "Launching Skydive..."
  LAUNCH_AGENT_PLIST="${HOME}/Library/LaunchAgents/com.skydive.macos.plist"
  if [[ "${INSTALL_LAUNCH_AGENT}" == "1" && -f "${LAUNCH_AGENT_PLIST}" ]]; then
    launchctl bootstrap "gui/$(id -u)" "${LAUNCH_AGENT_PLIST}" 2>/dev/null || launchctl kickstart -k "gui/$(id -u)/com.skydive.macos" 2>/dev/null || open "${TARGET_APP}"
  else
    open "${TARGET_APP}"
  fi
fi

echo "Skydive installation complete!"
