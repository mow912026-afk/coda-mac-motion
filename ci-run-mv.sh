#!/usr/bin/env bash
set -euo pipefail

export GITHUB_TOKEN="${GITHUB_TOKEN:-$GH_TOKEN}"
export GITHUB_REPOSITORY="${GITHUB_REPOSITORY:-mow912026-afk/coda-mac-motion}"
export GITHUB_RUN_ID="${GITHUB_RUN_ID:-0}"

perl -0pi -e 's/\$\{\{\s*secrets\.GITHUB_TOKEN\s*\}\}/$ENV{GITHUB_TOKEN}/g; s/\$\{\{\s*github\.repository\s*\}\}/$ENV{GITHUB_REPOSITORY}/g; s/\$\{\{\s*github\.run_id\s*\}\}/$ENV{GITHUB_RUN_ID}/g' ci-build-mv.sh

bash ci-build-mv.sh
