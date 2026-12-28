#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CONFIG="release"
INSTALL_DIR="${HOME}/Applications"
MACQ_LANE="cpu"
INSTALL_LAUNCH_AGENT="1"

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
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

APP_BUNDLE="${INSTALL_DIR}/Skydive.app"
CONTENTS_DIR="${APP_BUNDLE}/Contents"
MACOS_DIR="${CONTENTS_DIR}/MacOS"

echo "Building skydive-app (${CONFIG})..."
cd "${REPO_ROOT}"
if command -v macq >/dev/null 2>&1; then
  macq "${MACQ_LANE}" --harness antigravity --label "skydive_app_${CONFIG}" -- swift build -c "${CONFIG}" --product skydive-app
else
  swift build -c "${CONFIG}" --product skydive-app
fi

BIN_PATH="${REPO_ROOT}/.build/${CONFIG}/skydive-app"
if [[ ! -x "${BIN_PATH}" ]]; then
  echo "Expected binary not found at ${BIN_PATH}" >&2
  exit 1
fi

echo "Packaging ${APP_BUNDLE}..."
mkdir -p "${MACOS_DIR}"
rm -f "${MACOS_DIR}/skydive-app"
cp -f "${BIN_PATH}" "${MACOS_DIR}/skydive-app"
chmod +x "${MACOS_DIR}/skydive-app"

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
    <string>0.2.0</string>
    <key>CFBundleVersion</key>
    <string>2</string>
    <key>LSMinimumSystemVersion</key>
    <string>26.0</string>
    <key>LSUIElement</key>
    <true/>
    <key>SkydiveRepoRoot</key>
    <string>${REPO_ROOT}</string>
    <key>NSMicrophoneUsageDescription</key>
    <string>Skydive records your voice locally when you press Fn + Space to dictate text at your cursor.</string>
    <key>NSSpeechRecognitionUsageDescription</key>
    <string>Skydive uses on-device Apple Speech recognition as an automatic local fallback for dictation.</string>
    <key>NSAppleEventsUsageDescription</key>
    <string>Skydive optionally inspects Terminal windows when Agent + Dictation mode is enabled.</string>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
PLIST

# Sign with a persistent local Code Signing identity (instead of ad-hoc `--sign -`)
# so the Designated Requirement binds to the stable certificate leaf SHA-1 + bundle ID
# rather than per-build `cdhash` — preserving macOS Accessibility & Microphone permissions
# across every future rebuild and reinstall.
CERT_SHA1="$("${REPO_ROOT}/scripts/ensure_codesign_identity.sh")"
DESIGNATED_REQ="designated => identifier \"com.skydive.macos\" and certificate leaf = H\"${CERT_SHA1}\""

codesign --force --deep \
  --sign "${CERT_SHA1}" \
  --identifier "com.skydive.macos" \
  --requirements "=${DESIGNATED_REQ}" \
  "${APP_BUNDLE}"

codesign --verify --deep --strict "${APP_BUNDLE}"
echo "Built and persistently signed (${CERT_SHA1}): ${APP_BUNDLE}"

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
    <string>${MACOS_DIR}/skydive-app</string>
  </array>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <dict>
    <key>SuccessfulExit</key>
    <false/>
  </dict>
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
