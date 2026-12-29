#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION_OVERRIDE=""
SIGN_IDENTITY="adhoc"
GITHUB_REPO="${SKYDIVE_GITHUB_REPO:-F-Stuckmann/skydive}"
SKIP_METAL_HELPER="0"
SKIP_DMG="0"
NIGHTLY="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version)
      VERSION_OVERRIDE="$2"
      shift 2
      ;;
    --sign-identity)
      SIGN_IDENTITY="$2"
      shift 2
      ;;
    --github-repo)
      GITHUB_REPO="$2"
      shift 2
      ;;
    --skip-metal-helper)
      SKIP_METAL_HELPER="1"
      shift
      ;;
    --skip-dmg)
      SKIP_DMG="1"
      shift
      ;;
    --nightly)
      NIGHTLY="1"
      SKIP_DMG="1"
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
  VERSION="0.2.0"
fi
VERSION="${VERSION#v}"

if [[ "${NIGHTLY}" == "1" ]]; then
  RELEASE_DIR="${REPO_ROOT}/dist/release/nightly"
  APP_STAGE_DIR="${REPO_ROOT}/dist/stage-nightly"
  DMG_STAGE_DIR="${REPO_ROOT}/dist/dmg-nightly"
  ZIP_NAME="Skydive-nightly-macos-arm64.zip"
  DMG_NAME="Skydive-nightly-macos-arm64.dmg"
  UPDATE_CHANNEL="head"
else
  RELEASE_DIR="${REPO_ROOT}/dist/release/v${VERSION}"
  APP_STAGE_DIR="${REPO_ROOT}/dist/stage-v${VERSION}"
  DMG_STAGE_DIR="${REPO_ROOT}/dist/dmg-v${VERSION}"
  ZIP_NAME="Skydive-v${VERSION}-macos-arm64.zip"
  DMG_NAME="Skydive-v${VERSION}-macos-arm64.dmg"
  UPDATE_CHANNEL="releases"
fi

SHORT_COMMIT="$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo "unknown")"
FULL_COMMIT="$(git -C "${REPO_ROOT}" rev-parse HEAD 2>/dev/null || echo "")"
PUBLISHED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

rm -rf "${RELEASE_DIR}" "${APP_STAGE_DIR}" "${DMG_STAGE_DIR}"
mkdir -p "${RELEASE_DIR}" "${APP_STAGE_DIR}" "${DMG_STAGE_DIR}"

BUILD_ARGS=(
  --release-bundle
  --install-dir "${APP_STAGE_DIR}"
  --sign-identity "${SIGN_IDENTITY}"
  --github-repo "${GITHUB_REPO}"
  --version "${VERSION}"
  --channel "${UPDATE_CHANNEL}"
)
if [[ "${SKIP_METAL_HELPER}" == "1" ]]; then
  BUILD_ARGS+=(--skip-metal-helper)
fi

"${REPO_ROOT}/scripts/build_app_bundle.sh" "${BUILD_ARGS[@]}"

STAGED_APP="${APP_STAGE_DIR}/Skydive.app"

echo "Creating ${ZIP_NAME}..."
ditto -c -k --sequesterRsrc --keepParent "${STAGED_APP}" "${RELEASE_DIR}/${ZIP_NAME}"

cp -f "${REPO_ROOT}/scripts/install.sh" "${RELEASE_DIR}/install.sh"
chmod +x "${RELEASE_DIR}/install.sh"

if [[ "${SKIP_DMG}" == "0" ]]; then
  echo "Staging DMG contents..."
  ditto "${STAGED_APP}" "${DMG_STAGE_DIR}/Skydive.app"
  ln -s /Applications "${DMG_STAGE_DIR}/Applications"

  cat > "${DMG_STAGE_DIR}/Install Skydive & Default Models.command" <<'CMD'
#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_APP="${SCRIPT_DIR}/Skydive.app"

if [[ -w "/Applications" ]]; then
  INSTALL_DIR="/Applications"
else
  INSTALL_DIR="${HOME}/Applications"
fi
TARGET_APP="${INSTALL_DIR}/Skydive.app"

echo "=== Installing Skydive to ${TARGET_APP} ==="
mkdir -p "${INSTALL_DIR}"
rm -rf "${TARGET_APP}.bak"
if [[ -e "${TARGET_APP}" ]]; then
  mv "${TARGET_APP}" "${TARGET_APP}.bak"
fi
ditto "${SRC_APP}" "${TARGET_APP}"
rm -rf "${TARGET_APP}.bak"
xattr -dr com.apple.quarantine "${TARGET_APP}" 2>/dev/null || true

CODESIGN_INFO="$(codesign -dvvv "${TARGET_APP}" 2>&1 || true)"
if echo "${CODESIGN_INFO}" | grep -q 'Signature=adhoc\|TeamIdentifier=not set'; then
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
      codesign --force --deep --sign "${CERT_SHA1}" --identifier "com.skydive.macos" --requirements "=${DESIGNATED_REQ}" "${TARGET_APP}" 2>/dev/null || true
    fi
  fi
fi

mkdir -p "${HOME}/.local/bin"
ln -sf "${TARGET_APP}/Contents/MacOS/skydive" "${HOME}/.local/bin/skydive"

echo ""
echo "=== Downloading default local models (Whisper ANE + Qwen3-1.7B-4bit) ==="
"${TARGET_APP}/Contents/MacOS/skydive" models download --default

echo ""
echo "=== Launching Skydive ==="
open -n "${TARGET_APP}"
echo "Done! You can now eject the Skydive disk image."
CMD
  chmod +x "${DMG_STAGE_DIR}/Install Skydive & Default Models.command"

  echo "Creating ${DMG_NAME}..."
  hdiutil create \
    -volname "Skydive v${VERSION}" \
    -srcfolder "${DMG_STAGE_DIR}" \
    -ov -format UDZO \
    "${RELEASE_DIR}/${DMG_NAME}"
fi

echo "Generating SHA256SUMS.txt..."
(
  cd "${RELEASE_DIR}"
  CHECKSUM_TARGETS=("${ZIP_NAME}" "install.sh")
  if [[ -f "${DMG_NAME}" ]]; then
    CHECKSUM_TARGETS=("${ZIP_NAME}" "${DMG_NAME}" "install.sh")
  fi
  shasum -a 256 "${CHECKSUM_TARGETS[@]}" > SHA256SUMS.txt
)

if [[ "${NIGHTLY}" == "1" ]]; then
  ZIP_SHA256="$(awk -v name="${ZIP_NAME}" '$2 == name { print $1; exit }' "${RELEASE_DIR}/SHA256SUMS.txt")"
  cat > "${RELEASE_DIR}/nightly.json" <<JSON
{
  "tag": "nightly",
  "version": "${VERSION}",
  "commit": "${SHORT_COMMIT}",
  "fullCommit": "${FULL_COMMIT}",
  "publishedAt": "${PUBLISHED_AT}",
  "assetName": "${ZIP_NAME}",
  "sha256": "${ZIP_SHA256}"
}
JSON
fi

rm -rf "${APP_STAGE_DIR}" "${DMG_STAGE_DIR}"
echo "Release bundle ready in ${RELEASE_DIR}:"
ls -lh "${RELEASE_DIR}"
