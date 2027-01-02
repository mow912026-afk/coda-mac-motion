#!/usr/bin/env bash
set -euo pipefail

export GITHUB_TOKEN="${GITHUB_TOKEN:-$GH_TOKEN}"
export GITHUB_REPOSITORY="${GITHUB_REPOSITORY:-mow912026-afk/coda-mac-motion}"
export GITHUB_RUN_ID="${GITHUB_RUN_ID:-0}"

perl -0pi -e 's/\$\{\{\s*secrets\.GITHUB_TOKEN\s*\}\}/$ENV{GITHUB_TOKEN}/g; s/\$\{\{\s*github\.repository\s*\}\}/$ENV{GITHUB_REPOSITORY}/g; s/\$\{\{\s*github\.run_id\s*\}\}/$ENV{GITHUB_RUN_ID}/g' ci-build-mv.sh

# git -C src changes the patch lookup directory, so patches live one level up.
perl -0pi -e 's/git -C src apply --check motion-mac\.patch/git -C src apply --check ..\/motion-mac.patch/g; s/git -C src apply motion-mac\.patch/git -C src apply ..\/motion-mac.patch/g; s/git -C src apply --check coda-mv-first-packet\.patch/git -C src apply --check ..\/coda-mv-first-packet.patch/g; s/git -C src apply coda-mv-first-packet\.patch/git -C src apply ..\/coda-mv-first-packet.patch/g' ci-build-mv.sh

# First acceptance packet only needs this Mac's arm64 debug slice.
perl -0pi -e 's#ARCHES="arm64 x86_64" Scripts/build-app\.sh release#ARCHES="arm64" Scripts/build-app.sh debug#g' ci-build-mv.sh

bash ci-build-mv.sh
