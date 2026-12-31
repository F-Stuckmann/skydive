#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CONFIG="release"
if [[ -w "/Applications" ]]; then
  INSTALL_DIR="/Applications"
else
  INSTALL_DIR="${HOME}/Applications"
fi
MACQ_LANE="cpu"
INSTALL_LAUNCH_AGENT="1"
LAUNCH_APP="1"
EXPLICIT_LAUNCH="0"
RELEASE_BUNDLE="0"
SIGN_IDENTITY="local"
GITHUB_REPO="${SKYDIVE_GITHUB_REPO:-F-Stuckmann/skydive}"
SKIP_METAL_HELPER="0"
SKIP_AEC3_HELPER="0"
VERSION_OVERRIDE=""
BUILD_NUMBER="${SKYDIVE_BUILD_NUMBER:-2}"
COMMIT_OVERRIDE=""
CHANNEL_OVERRIDE=""
SCRATCH_PATH=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --debug)
      CONFIG="debug"
      shift
      ;;
    --bg)
      MACQ_LANE="bg"
      shift
      ;;
    --install-dir)
      INSTALL_DIR="$2"
      shift 2
      ;;
    --no-launch-agent)
      INSTALL_LAUNCH_AGENT="0"
      shift
      ;;
    --no-launch)
      LAUNCH_APP="0"
      EXPLICIT_LAUNCH="1"
      shift
      ;;
    --release-bundle)
      RELEASE_BUNDLE="1"
      INSTALL_LAUNCH_AGENT="0"
      if [[ "${EXPLICIT_LAUNCH}" == "0" ]]; then
        LAUNCH_APP="0"
      fi
      shift
      ;;
    --sign-identity)
      SIGN_IDENTITY="$2"
      shift 2
      ;;
    --github-repo)
      GITHUB_REPO="$2"
      shift 2
      ;;
    --version)
      VERSION_OVERRIDE="$2"
      shift 2
      ;;
    --commit)
      COMMIT_OVERRIDE="$2"
      shift 2
      ;;
    --channel)
      CHANNEL_OVERRIDE="$2"
      shift 2
      ;;
    --scratch-path)
      SCRATCH_PATH="$2"
      shift 2
      ;;
    --skip-metal-helper)
      SKIP_METAL_HELPER="1"
      shift
      ;;
    --skip-aec3-helper)
      SKIP_AEC3_HELPER="1"
      shift
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

VERSION="${VERSION_OVERRIDE}"
if [[ -z "${VERSION}" && -f "${REPO_ROOT}/VERSION" ]]; then
  VERSION="$(tr -d '[:space:]' < "${REPO_ROOT}/VERSION")"
fi
if [[ -z "${VERSION}" ]]; then
  VERSION="0.8.0"
fi
VERSION="${VERSION#v}"

if [[ -n "${COMMIT_OVERRIDE}" ]]; then
  GIT_COMMIT="${COMMIT_OVERRIDE}"
else
  GIT_COMMIT="$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo "unknown")"
fi

if [[ -n "${CHANNEL_OVERRIDE}" ]]; then
  UPDATE_CHANNEL="${CHANNEL_OVERRIDE}"
elif [[ "${RELEASE_BUNDLE}" == "1" ]]; then
  UPDATE_CHANNEL="releases"
else
  UPDATE_CHANNEL="head"
fi

BUILD_DIR="${REPO_ROOT}/.build"
SWIFT_SCRATCH_ARGS=()
if [[ -n "${SCRATCH_PATH}" ]]; then
  BUILD_DIR="${SCRATCH_PATH}"
  SWIFT_SCRATCH_ARGS=(--scratch-path "${SCRATCH_PATH}")
fi

APP_BUNDLE="${INSTALL_DIR}/Skydive.app"
BUNDLE_ID="com.skydive.macos"
TMP_STAGE_ROOT=""
if [[ "${RELEASE_BUNDLE}" == "0" ]]; then
  TMP_STAGE_ROOT="$(mktemp -d /tmp/skydive-local-stage-XXXXXX)"
  trap 'rm -rf "${TMP_STAGE_ROOT}"' EXIT
  STAGED_APP="${TMP_STAGE_ROOT}/Skydive.app"
else
  STAGED_APP="${APP_BUNDLE}"
fi
CONTENTS_DIR="${STAGED_APP}/Contents"
MACOS_DIR="${CONTENTS_DIR}/MacOS"
HELPERS_DIR="${CONTENTS_DIR}/Helpers"
RESOURCES_DIR="${CONTENTS_DIR}/Resources"

OLD_DESIGNATED_REQ=""
if [[ "${RELEASE_BUNDLE}" == "0" && -d "${APP_BUNDLE}" ]]; then
  OLD_DESIGNATED_REQ="$(codesign -dr - "${APP_BUNDLE}" 2>&1 | sed -n 's/^.*designated => //p' | head -n 1 || true)"
fi

echo "Building skydive-app and skydive CLI v${VERSION} (${CONFIG}, channel=${UPDATE_CHANNEL}, commit=${GIT_COMMIT})..."
cd "${REPO_ROOT}"
if [[ -z "${CI:-}" ]] && command -v macq >/dev/null 2>&1; then
  macq "${MACQ_LANE}" --harness antigravity --label "skydive_app_${CONFIG}" -- swift build -c "${CONFIG}" ${SWIFT_SCRATCH_ARGS[@]+"${SWIFT_SCRATCH_ARGS[@]}"} --product skydive-app
  macq "${MACQ_LANE}" --harness antigravity --label "skydive_cli_${CONFIG}" -- swift build -c "${CONFIG}" ${SWIFT_SCRATCH_ARGS[@]+"${SWIFT_SCRATCH_ARGS[@]}"} --product skydive
else
  swift build -c "${CONFIG}" ${SWIFT_SCRATCH_ARGS[@]+"${SWIFT_SCRATCH_ARGS[@]}"} --product skydive-app
  swift build -c "${CONFIG}" ${SWIFT_SCRATCH_ARGS[@]+"${SWIFT_SCRATCH_ARGS[@]}"} --product skydive
fi

APP_BIN_PATH="${BUILD_DIR}/${CONFIG}/skydive-app"
CLI_BIN_PATH="${BUILD_DIR}/${CONFIG}/skydive"
if [[ ! -x "${APP_BIN_PATH}" ]]; then
  echo "Expected app binary not found at ${APP_BIN_PATH}" >&2
  exit 1
fi
if [[ ! -x "${CLI_BIN_PATH}" ]]; then
  echo "Expected CLI binary not found at ${CLI_BIN_PATH}" >&2
  exit 1
fi

echo "Packaging ${STAGED_APP} (target: ${APP_BUNDLE})..."
mkdir -p "${MACOS_DIR}" "${HELPERS_DIR}" "${RESOURCES_DIR}"
rm -f "${MACOS_DIR}/skydive-app" "${MACOS_DIR}/skydive"
cp -f "${APP_BIN_PATH}" "${MACOS_DIR}/skydive-app"
cp -f "${CLI_BIN_PATH}" "${MACOS_DIR}/skydive"
chmod +x "${MACOS_DIR}/skydive-app" "${MACOS_DIR}/skydive"

# Bundle persistent local signing identity helper so standalone release installs
# and self-updates can preserve macOS TCC permissions without a repo checkout.
cp -f "${REPO_ROOT}/scripts/ensure_codesign_identity.sh" "${RESOURCES_DIR}/ensure_codesign_identity.sh"
chmod +x "${RESOURCES_DIR}/ensure_codesign_identity.sh"

# Compile & bundle native Metal+ANE single-encoder helper binary
METAL_HELPER_OUT="${HELPERS_DIR}/qwen3_metal_single_encoder"
METAL_HELPER_SRC="${REPO_ROOT}/scripts/qwen3_metal_single_encoder.mm"
if [[ "${SKIP_METAL_HELPER}" == "0" && -f "${METAL_HELPER_SRC}" ]]; then
  echo "Building Metal+ANE helper qwen3_metal_single_encoder..."
  rm -f "${METAL_HELPER_OUT}"
  xcrun clang++ -arch arm64 -std=c++17 -O3 -fobjc-arc \
    -framework Foundation -framework Metal -framework IOSurface \
    -o "${METAL_HELPER_OUT}" "${METAL_HELPER_SRC}"
  chmod +x "${METAL_HELPER_OUT}"
  if [[ "${RELEASE_BUNDLE}" == "0" ]]; then
    mkdir -p "${REPO_ROOT}/.build"
    cp -f "${METAL_HELPER_OUT}" "${REPO_ROOT}/.build/qwen3_metal_single_encoder"
    chmod +x "${REPO_ROOT}/.build/qwen3_metal_single_encoder"
  fi
fi

# Compile & bundle dual-path sonora-aec3 C-ABI dynamic library (0% GPU/ANE music echo cancellation)
AEC3_HELPER_OUT="${HELPERS_DIR}/libskydive_aec3.dylib"
AEC3_CRATE_TOML="${REPO_ROOT}/Helpers/skydive-aec3/Cargo.toml"
if [[ "${SKIP_AEC3_HELPER}" == "0" && -f "${AEC3_CRATE_TOML}" ]]; then
  if command -v cargo >/dev/null 2>&1; then
    echo "Building sonora-aec3 helper libskydive_aec3.dylib..."
    if [[ -z "${CI:-}" ]] && command -v macq >/dev/null 2>&1; then
      macq "${MACQ_LANE}" --harness antigravity --label "skydive_aec3_dylib" -- cargo build --release --manifest-path "${AEC3_CRATE_TOML}"
    else
      cargo build --release --manifest-path "${AEC3_CRATE_TOML}"
    fi
    AEC3_BUILT="${REPO_ROOT}/Helpers/skydive-aec3/target/release/libskydive_aec3.dylib"
    if [[ -f "${AEC3_BUILT}" ]]; then
      rm -f "${AEC3_HELPER_OUT}"
      cp -f "${AEC3_BUILT}" "${AEC3_HELPER_OUT}"
      chmod +x "${AEC3_HELPER_OUT}"
      if [[ "${RELEASE_BUNDLE}" == "0" ]]; then
        mkdir -p "${REPO_ROOT}/.build"
        cp -f "${AEC3_BUILT}" "${REPO_ROOT}/.build/libskydive_aec3.dylib"
        chmod +x "${REPO_ROOT}/.build/libskydive_aec3.dylib"
      fi
    fi
  else
    echo "Warning: cargo not found; skipping libskydive_aec3.dylib (Music AEC3 will degrade to passthrough)." >&2
  fi
fi

REPO_ROOT_PLIST_ENTRY=""
if [[ "${RELEASE_BUNDLE}" == "0" ]]; then
  REPO_ROOT_PLIST_ENTRY="    <key>SkydiveRepoRoot</key>
    <string>${REPO_ROOT}</string>"
fi

cat > "${CONTENTS_DIR}/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleDisplayName</key>
    <string>Skydive</string>
    <key>CFBundleExecutable</key>
    <string>skydive-app</string>
    <key>CFBundleIdentifier</key>
    <string>com.skydive.macos</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>Skydive</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>${VERSION}</string>
    <key>CFBundleVersion</key>
    <string>${BUILD_NUMBER}</string>
    <key>LSMinimumSystemVersion</key>
    <string>26.0</string>
    <key>LSUIElement</key>
    <true/>
    <key>SkydiveGitCommit</key>
    <string>${GIT_COMMIT}</string>
    <key>SkydiveGitHubRepo</key>
    <string>${GITHUB_REPO}</string>
    <key>SkydiveUpdateChannel</key>
    <string>${UPDATE_CHANNEL}</string>
${REPO_ROOT_PLIST_ENTRY}
    <key>NSMicrophoneUsageDescription</key>
    <string>Skydive records your voice locally when you press Fn + Space to dictate text at your cursor.</string>
    <key>NSAudioCaptureUsageDescription</key>
    <string>Skydive captures synchronized macOS speaker audio during dictation for Music Echo Cancellation (AEC3) and optional flagged clip evaluation.</string>
    <key>NSSpeechRecognitionUsageDescription</key>
    <string>Skydive uses on-device Apple Speech recognition as an automatic local fallback for dictation.</string>
    <key>NSAppleEventsUsageDescription</key>
    <string>Skydive optionally inspects Terminal windows when Agent + Dictation mode is enabled.</string>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
PLIST

# Sign binaries and staged bundle cleanly according to --sign-identity
if [[ "${SIGN_IDENTITY}" == "adhoc" ]]; then
  if [[ -x "${METAL_HELPER_OUT}" ]]; then
    codesign --force --sign - "${METAL_HELPER_OUT}"
  fi
  if [[ -f "${AEC3_HELPER_OUT}" ]]; then
    codesign --force --sign - "${AEC3_HELPER_OUT}"
  fi
  codesign --force --sign - "${MACOS_DIR}/skydive"
  codesign --force --deep --sign - --identifier "${BUNDLE_ID}" "${STAGED_APP}"
  SIGNED_DESC="adhoc"
elif [[ "${SIGN_IDENTITY}" == "local" ]]; then
  # Sign with a persistent local Code Signing identity (instead of ad-hoc `--sign -`)
  # so the Designated Requirement binds to the stable certificate leaf SHA-1 + bundle ID
  # rather than per-build `cdhash` — preserving macOS Accessibility & Microphone permissions
  # across every future rebuild and reinstall.
  CERT_SHA1="$("${REPO_ROOT}/scripts/ensure_codesign_identity.sh")"
  DESIGNATED_REQ="designated => identifier \"${BUNDLE_ID}\" and certificate leaf = H\"${CERT_SHA1}\""
  if [[ -x "${METAL_HELPER_OUT}" ]]; then
    codesign --force --sign "${CERT_SHA1}" "${METAL_HELPER_OUT}"
  fi
  if [[ -f "${AEC3_HELPER_OUT}" ]]; then
    codesign --force --sign "${CERT_SHA1}" "${AEC3_HELPER_OUT}"
  fi
  codesign --force --sign "${CERT_SHA1}" "${MACOS_DIR}/skydive"
  codesign --force --deep \
    --sign "${CERT_SHA1}" \
    --identifier "${BUNDLE_ID}" \
    --requirements "=${DESIGNATED_REQ}" \
    "${STAGED_APP}"
  SIGNED_DESC="local:${CERT_SHA1}"
else
  # Explicit Developer ID or custom keychain identity
  if [[ -x "${METAL_HELPER_OUT}" ]]; then
    codesign --force --options runtime --timestamp --sign "${SIGN_IDENTITY}" "${METAL_HELPER_OUT}"
  fi
  if [[ -f "${AEC3_HELPER_OUT}" ]]; then
    codesign --force --options runtime --timestamp --sign "${SIGN_IDENTITY}" "${AEC3_HELPER_OUT}"
  fi
  codesign --force --options runtime --timestamp --sign "${SIGN_IDENTITY}" "${MACOS_DIR}/skydive"
  codesign --force --deep --options runtime --timestamp \
    --sign "${SIGN_IDENTITY}" \
    --identifier "${BUNDLE_ID}" \
    "${STAGED_APP}"
  SIGNED_DESC="${SIGN_IDENTITY}"
fi

codesign --verify --deep --strict "${STAGED_APP}"

if [[ "${RELEASE_BUNDLE}" == "0" ]]; then
  # Stop LaunchAgent FIRST (before pkill) so KeepAlive never respawns a duplicate while swapping.
  UID_NUM="$(id -u)"
  if launchctl print "gui/${UID_NUM}/${BUNDLE_ID}" >/dev/null 2>&1; then
    launchctl bootout "gui/${UID_NUM}/${BUNDLE_ID}" 2>/dev/null || true
  fi
  # Cancel any leftover background self-updater builds and terminate all running Skydive instances.
  pkill -f 'skydive-update-' 2>/dev/null || true
  if pgrep -x skydive-app >/dev/null 2>&1; then
    pkill -x skydive-app 2>/dev/null || true
    for _ in $(seq 1 20); do
      if ! pgrep -x skydive-app >/dev/null 2>&1; then break; fi
      sleep 0.25
    done
  fi

  # Atomically swap staged bundle into canonical APP_BUNDLE (overwriting any GitHub package install).
  mkdir -p "${INSTALL_DIR}"
  BACKUP_APP="${TMP_STAGE_ROOT}/Skydive.app.bak"
  rm -rf "${BACKUP_APP}"
  if [[ -e "${APP_BUNDLE}" ]]; then
    mv "${APP_BUNDLE}" "${BACKUP_APP}"
  fi
  if ! mv "${STAGED_APP}" "${APP_BUNDLE}"; then
    if [[ -e "${BACKUP_APP}" ]]; then
      mv "${BACKUP_APP}" "${APP_BUNDLE}"
    fi
    echo "Failed to swap Skydive.app into ${APP_BUNDLE}" >&2
    exit 1
  fi
  rm -rf "${BACKUP_APP}"

  # Enforce single canonical install: remove any stale duplicate in the other Applications folder.
  for OTHER_APP in "/Applications/Skydive.app" "${HOME}/Applications/Skydive.app"; do
    if [[ "${OTHER_APP}" != "${APP_BUNDLE}" && -d "${OTHER_APP}" ]]; then
      rm -rf "${OTHER_APP}"
      echo "Removed duplicate Skydive.app at ${OTHER_APP} (canonical install: ${APP_BUNDLE})"
    fi
  done

  # Symlink `skydive` CLI to the canonical bundle.
  mkdir -p "${HOME}/.local/bin"
  ln -sf "${APP_BUNDLE}/Contents/MacOS/skydive" "${HOME}/.local/bin/skydive"
fi

echo "Built and signed (${SIGNED_DESC}) v${VERSION} (${GIT_COMMIT}): ${APP_BUNDLE}"

if [[ "${RELEASE_BUNDLE}" == "0" && -n "${OLD_DESIGNATED_REQ}" ]]; then
  NEW_DESIGNATED_REQ="$(codesign -dr - "${APP_BUNDLE}" 2>&1 | sed -n 's/^.*designated => //p' | head -n 1 || true)"
  if [[ -n "${NEW_DESIGNATED_REQ}" && "${OLD_DESIGNATED_REQ}" != "${NEW_DESIGNATED_REQ}" ]]; then
    echo "Code signing designated requirement changed; resetting stale Accessibility TCC entry for ${BUNDLE_ID}..."
    /usr/bin/tccutil reset Accessibility "${BUNDLE_ID}" || true
  fi
fi

if [[ "${INSTALL_LAUNCH_AGENT}" == "1" ]]; then
  LAUNCH_AGENTS_DIR="${HOME}/Library/LaunchAgents"
  LAUNCH_AGENT_LABEL="${BUNDLE_ID}"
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
    <string>${APP_BUNDLE}/Contents/MacOS/skydive-app</string>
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

if [[ "${RELEASE_BUNDLE}" == "0" && "${LAUNCH_APP}" == "1" ]]; then
  LAUNCH_AGENT_PLIST="${HOME}/Library/LaunchAgents/${BUNDLE_ID}.plist"
  if [[ "${INSTALL_LAUNCH_AGENT}" == "1" && -f "${LAUNCH_AGENT_PLIST}" ]]; then
    launchctl bootstrap "gui/$(id -u)" "${LAUNCH_AGENT_PLIST}" 2>/dev/null \
      || launchctl kickstart -k "gui/$(id -u)/${BUNDLE_ID}" 2>/dev/null \
      || open "${APP_BUNDLE}"
  else
    open "${APP_BUNDLE}"
  fi
  echo "Launched single Skydive instance: ${APP_BUNDLE}"
fi
