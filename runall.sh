#!/bin/bash
# Run bench/bench_all.py on every annotated JSONL file of a folder, twice:
# with all the cores (max), then with one worker (onethread).
#
#   ./runall.sh DATA_DIR [OUT_DIR] [bench_all options...]
#
#   ./runall.sh data results                          # everything
#   ./runall.sh data results --timeout 14400          # stop a tool after 4 hours
#   ./runall.sh data /tmp/try --tools unpii-standard,presidio --limit 200
#
# For each DATA_DIR/NAME.jsonl and each RUN of max, onethread, in OUT_DIR
# (default: results):
#   NAME.RUN.json        the full report of bench_all (-o)
#   NAME.RUN.docs.jsonl  the counts per document of every tool
#   NAME.RUN.txt         the comparison table, with one table per tool (--detail)
#   NAME.RUN.log         the progress lines of the run
# The options given go to both runs; --workers is set by the script.
# All the files are run with all the cores first, then all of them with one
# worker: the longest runs come last.
#
# A report that is already finished is skipped, so an interrupted run is
# started again with the same command; FORCE=1 runs everything again. A run
# that fails does not stop the others: the exit code is 1 when one did.

set -u

if [ $# -lt 1 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
    sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi

data_dir=$1
shift
out_dir=results
if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then  # not an option: the output folder
    out_dir=$1
    shift
fi
for option in "$@"; do
    case $option in
        --workers|--workers=*) echo "--workers is set by this script (all the cores, then 1)" >&2; exit 2 ;;
    esac
done
root=$(cd "$(dirname "$0")" && pwd)

if [ ! -d "$data_dir" ]; then
    echo "$data_dir: no such folder" >&2
    exit 2
fi
shopt -s nullglob
files=("$data_dir"/*.jsonl)
if [ ${#files[@]} -eq 0 ]; then
    echo "$data_dir: no .jsonl file" >&2
    exit 2
fi
mkdir -p "$out_dir" || exit 2

if [ -n "$(git -C "$root" status --porcelain --untracked-files=no 2>/dev/null)" ]; then
    echo "warning: uncommitted changes, the reports will say \"dirty\": true" >&2
fi

failed=()
total=$((2 * ${#files[@]}))
n=0
for run in max onethread; do
    workers=()
    if [ "$run" = onethread ]; then
        workers=(--workers 1)
    fi
    for file in "${files[@]}"; do
        n=$((n + 1))
        name=$(basename "$file" .jsonl)
        base=$out_dir/$name.$run
        if [ -z "${FORCE:-}" ] && [ -f "$base.json" ] && ! grep -q '"finished": null' "$base.json"; then
            echo "[$n/$total] $name.$run: $base.json is finished, skipped (FORCE=1 to run it again)" >&2
            continue
        fi
        echo "[$n/$total] $name.$run: $(date '+%F %T')" >&2
        if (cd "$root" && uv run python bench/bench_all.py "$(realpath "$file")" --detail \
                -o "$(realpath "$out_dir")/$name.$run.json" "$@" "${workers[@]}") \
                > "$base.txt" 2> >(tee "$base.log" >&2); then
            echo "[$n/$total] $name.$run: done, $base.{json,docs.jsonl,txt,log}" >&2
        else
            echo "[$n/$total] $name.$run: FAILED, see $base.log" >&2
            failed+=("$name.$run")
        fi
    done
done

if [ ${#failed[@]} -gt 0 ]; then
    echo "failed: ${failed[*]}" >&2
    exit 1
fi
echo "all done: $out_dir" >&2
