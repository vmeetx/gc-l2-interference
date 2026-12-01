#!/bin/bash
# REPO HEADER (2026-10-22). Purpose: extract per-epoch rows from run logs into results_combined.tsv. Run: bash extract_results.sh <dirs...>.
# Supersedes: none. Appends rows; header written only when the file does not exist.
OUTFILE="results_combined.tsv"
EXTRACTED_AT=$(date '+%Y-%m-%d %H:%M:%S')

# Write the header only when the file does not exist yet; otherwise append rows to it.
if [ ! -f "$OUTFILE" ]; then
    echo -e "run\tgpu\tepoch\tstatus\ttimestamp\twarm_delta_cyc\twarm_delta_pct\tsolo_cyc\tcoex_cyc\tw_low_mb\tw_high_mb\tw_range_mb\tpinned_cyc\thalf_pinned_cyc\tunpinned_cyc\ts12_verdict\tnull_evict_floor\tl2_lat\thbm_lat\tvictim_mb\tghz\tgpu_dir\textracted_at" > "$OUTFILE"
fi

for DIR in "$@"; do
    # build a set of contaminated epoch numbers for this dir
    declare -A CONTAMINATED_EPOCHS
    for CLOG in "$DIR"/epoch_*CONTAMINATED*.log; do
        [ -f "$CLOG" ] || continue
        N=$(basename "$CLOG" | grep -o 'epoch_[0-9]*' | grep -o '[0-9]*')
        CONTAMINATED_EPOCHS[$N]=1
    done

    for LOG in "$DIR"/epoch_*.log; do
        [ -f "$LOG" ] || continue
        [[ "$LOG" == *CONTAMINATED* ]] && continue

        EPOCH=$(basename "$LOG" .log | grep -o '[0-9]*')
        RUN=$(basename "$DIR")

        # flag the epoch before any contaminated epoch as SUSPECT
        NEXT=$((10#$EPOCH + 1))
        PRINTF_NEXT=$(printf '%02d' $NEXT)
        if [ "${CONTAMINATED_EPOCHS[$PRINTF_NEXT]+_}" ]; then
            STATUS="SUSPECT"
        else
            STATUS="CLEAN"
        fi

        GPU=$(grep "h100_verify Rev17" "$LOG" | grep -o 'GPU [0-9]*' | awk '{print $2}' | head -1)
        TS=$(grep "h100_verify Rev17" "$LOG" | grep -o '[0-9]\{4\}-[0-9]\{2\}-[0-9]\{2\} [0-9:]*' | head -1)
        WARM_DELTA=$(grep "warm_delta =" "$LOG" | grep -o '[0-9]* cyc' | awk '{print $1}' | head -1)
        WARM_DELTA_PCT=$(grep "warm_delta =" "$LOG" | grep -o '([0-9.]*%)' | tr -d '()%' | head -1)
        SOLO=$(grep "RHO.*SUMMARY" "$LOG" | grep -o 'solo=[0-9]*' | cut -d= -f2 | head -1)
        COEX=$(grep "RHO.*SUMMARY" "$LOG" | grep -o 'coex=[0-9]*' | cut -d= -f2 | head -1)
        W_LOW=$(grep "W_interference = \[" "$LOG" | grep -o '\[[0-9.]*,' | tr -d '[,' | head -1)
        W_HIGH=$(grep "W_interference = \[" "$LOG" | grep -o ', [0-9.]*\]' | tr -d ', ]' | head -1)
        W_RANGE=$(grep "W_interference = \[" "$LOG" | grep -o 'range = [0-9.]* MB' | awk '{print $3}' | head -1)
        PINNED=$(grep "S12 pinned_coex" "$LOG" | grep -o 'p50 = [0-9]*' | awk '{print $3}' | head -1)
        HALF=$(grep "S12 half_pinned_coex" "$LOG" | grep -o 'p50 = [0-9]*' | awk '{print $3}' | head -1)
        UNPINNED=$(grep "S12 unpinned_coex" "$LOG" | grep -o 'p50 = [0-9]*' | awk '{print $3}' | head -1)
        S12=$(grep "S12 " "$LOG" | grep -E "PASS|WARN|FAIL" | grep -o '\[.*\]' | head -1 | tr -d '[]')
        NULL_FLOOR=$(grep "null eviction_rate=" "$LOG" | grep -o '=[0-9.]*' | tr -d '=' | head -1)
        L2_LAT=$(grep "l2_lat=" "$LOG" | grep "cyc" | grep -o 'l2_lat=[0-9.]*' | cut -d= -f2 | head -1)
        HBM_LAT=$(grep "hbm_lat=" "$LOG" | grep "cyc" | grep -o 'hbm_lat=[0-9.]*' | cut -d= -f2 | head -1)
        VICTIM_MB=$(grep "victim_elems recalibrated" "$LOG" | grep -o '([0-9.]* MB)' | tr -d '()MB ' | head -1)
        GHZ=$(grep "\[CLK\]" "$LOG" | grep -o '[0-9.]* GHz' | awk '{print $1}' | head -1)

        echo -e "${RUN}\t${GPU}\t${EPOCH}\t${STATUS}\t${TS}\t${WARM_DELTA}\t${WARM_DELTA_PCT}\t${SOLO}\t${COEX}\t${W_LOW}\t${W_HIGH}\t${W_RANGE}\t${PINNED}\t${HALF}\t${UNPINNED}\t${S12}\t${NULL_FLOOR}\t${L2_LAT}\t${HBM_LAT}\t${VICTIM_MB}\t${GHZ}\t${RUN}\t${EXTRACTED_AT}" | tee -a "$OUTFILE"
    done

    unset CONTAMINATED_EPOCHS
done

echo "Written to $OUTFILE"