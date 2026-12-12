#!/usr/bin/env bash
# PathTrack feasibility pull with cost guards.
#   1. Refuses to run unless the active account can see the measurement-lab project.
#   2. Dry-runs the query and stops if it would scan more than MAX_GB.
#   3. Runs it with --maximum_bytes_billed as a hard cap, in the measurement-lab
#      project (M-Lab pays), and writes results to a local file, never a BQ table.
# Usage: scripts/feasibility.sh [sql_file] [out_file]
set -euo pipefail

SQL="${1:-sql/feasibility.sql}"
OUT="${2:-data/sample_1k.json}"
PROJECT="measurement-lab"
MAX_GB="${MAX_GB:-200}"                       # stop if the dry run exceeds this
MAX_BYTES=$(( MAX_GB * 1000 * 1000 * 1000 ))

account=$(gcloud config get-value account 2>/dev/null || true)
[[ -n "$account" ]] || { echo "No gcloud account. Run: gcloud auth login" >&2; exit 1; }
echo "Account: $account   Billing project: $PROJECT"

# Fails fast if the account isn't in M-Lab Discuss yet.
bq --project_id="$PROJECT" ls --max_results=1 "$PROJECT:ndt" >/dev/null \
  || { echo "Can't list $PROJECT:ndt. Join M-Lab Discuss with $account first." >&2; exit 1; }

bytes=$(bq --project_id="$PROJECT" query --use_legacy_sql=false --dry_run --format=json < "$SQL" \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["statistics"]["totalBytesProcessed"])')
gb=$(python3 -c "print(f'{$bytes/1e9:.1f}')")
quota_pct=$(python3 -c "print(f'{$bytes/(10*2**40)*100:.2f}')")
echo "Dry run: ${gb} GB scanned (${quota_pct}% of the 10 TiB/day M-Lab quota)"

if (( bytes > MAX_BYTES )); then
  echo "Over MAX_GB=${MAX_GB}. Narrow the columns or date, or rerun with MAX_GB=<n>." >&2
  exit 1
fi

mkdir -p "$(dirname "$OUT")"
bq --project_id="$PROJECT" query --use_legacy_sql=false \
  --maximum_bytes_billed="$MAX_BYTES" \
  --format=json --max_rows=1000 < "$SQL" > "$OUT"
echo "Wrote $OUT ($(python3 -c "import json;print(len(json.load(open('$OUT'))))") rows)"
echo "${gb} GB" > "${OUT%.json}.bytes.txt"
