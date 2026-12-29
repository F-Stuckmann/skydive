#!/usr/bin/env bash
set -euo pipefail

# Idempotently ensures a persistent local self-signed Code Signing identity exists
# in the user's login keychain so macOS TCC permissions (Accessibility, Microphone,
# Speech Recognition) survive rebuilds & reinstalls of Skydive.app instead of resetting
# on every ad-hoc cdhash change.

IDENTITY_NAME="${SKYDIVE_CODESIGN_IDENTITY:-Skydive Local Code Signing}"
KEYCHAIN="${HOME}/Library/Keychains/login.keychain-db"
if [[ ! -f "${KEYCHAIN}" && -f "${HOME}/Library/Keychains/login.keychain" ]]; then
  KEYCHAIN="${HOME}/Library/Keychains/login.keychain"
fi

find_identity_sha1() {
  security find-identity -p codesigning "${KEYCHAIN}" 2>/dev/null \
    | awk -v name="\"${IDENTITY_NAME}\"" 'index($0, name) > 0 { print $2; exit }'
}

EXISTING_SHA1="$(find_identity_sha1 || true)"
if [[ -n "${EXISTING_SHA1}" ]]; then
  echo "${EXISTING_SHA1}"
  exit 0
fi

TMP_DIR="$(mktemp -d /tmp/skydive-codesign-XXXXXX)"
trap 'rm -rf "${TMP_DIR}"' EXIT

cat > "${TMP_DIR}/cert.cfg" <<EOF
[ req ]
default_bits       = 2048
distinguished_name = req_dn
x509_extensions    = v3_codesign
prompt             = no

[ req_dn ]
CN = ${IDENTITY_NAME}
O  = Skydive Local

[ v3_codesign ]
basicConstraints = critical, CA:FALSE
keyUsage         = critical, digitalSignature
extendedKeyUsage = critical, codeSigning
EOF

openssl req -x509 -newkey rsa:2048 -nodes \
  -keyout "${TMP_DIR}/key.pem" \
  -out "${TMP_DIR}/cert.pem" \
  -days 3650 \
  -config "${TMP_DIR}/cert.cfg" >/dev/null 2>&1

P12_PASS="skydive-local-import"
# Use legacy PKCS#12 cipher flags if OpenSSL 3+ is active so macOS Security.framework imports cleanly.
if openssl pkcs12 -help 2>&1 | grep -q -- "-legacy"; then
  openssl pkcs12 -export -legacy \
    -inkey "${TMP_DIR}/key.pem" \
    -in "${TMP_DIR}/cert.pem" \
    -out "${TMP_DIR}/identity.p12" \
    -passout "pass:${P12_PASS}" >/dev/null 2>&1
else
  openssl pkcs12 -export \
    -inkey "${TMP_DIR}/key.pem" \
    -in "${TMP_DIR}/cert.pem" \
    -out "${TMP_DIR}/identity.p12" \
    -passout "pass:${P12_PASS}" >/dev/null 2>&1
fi

security import "${TMP_DIR}/identity.p12" \
  -k "${KEYCHAIN}" \
  -P "${P12_PASS}" \
  -T /usr/bin/codesign \
  -T /usr/bin/security >/dev/null

NEW_SHA1="$(find_identity_sha1 || true)"
if [[ -z "${NEW_SHA1}" ]]; then
  echo "Failed to locate imported code signing identity '${IDENTITY_NAME}' in ${KEYCHAIN}" >&2
  exit 1
fi

echo "${NEW_SHA1}"
