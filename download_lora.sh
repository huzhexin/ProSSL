#!/bin/bash
# Download LoRa Dataset Day1/Device1~Device10
# Total: 10 devices × 10 files = 100 files, ~15GB

BASE_URL="https://research.engr.oregonstate.edu/hamdaoui/RFFP-dataset/LoRa-Dataset/Diff_Days_Outdoor_Setup/Day1"
SAVE_DIR="/Users/huzhexin/Desktop/ProSSL/data/lora_raw/Day1"
LOG_FILE="/Users/huzhexin/Desktop/ProSSL/download_progress.log"

echo "Starting LoRa dataset download..." | tee "$LOG_FILE"
echo "Target: Day1/Device1~Device10, 100 files (~15GB)" | tee -a "$LOG_FILE"
echo "Start time: $(date)" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

TOTAL=100
COUNT=0
FAILED=0

for device in $(seq 1 10); do
    for iq in $(seq 1 10); do
        COUNT=$((COUNT + 1))
        URL="${BASE_URL}/Device${device}/IQ_${iq}.dat"
        DEST="${SAVE_DIR}/Device${device}/IQ_${iq}.dat"
        
        # Skip if already downloaded
        if [ -f "$DEST" ]; then
            SIZE=$(stat -f%z "$DEST" 2>/dev/null || stat --printf="%s" "$DEST" 2>/dev/null)
            if [ "$SIZE" -gt 100000000 ]; then
                echo "[$COUNT/$TOTAL] SKIP (exists): Device${device}/IQ_${iq}.dat (${SIZE} bytes)" | tee -a "$LOG_FILE"
                continue
            fi
        fi
        
        echo "[$COUNT/$TOTAL] Downloading: Device${device}/IQ_${iq}.dat ..." | tee -a "$LOG_FILE"
        curl -L -# -o "$DEST" "$URL" 2>&1 | tail -1 | tee -a "$LOG_FILE"
        
        # Verify download
        if [ -f "$DEST" ]; then
            SIZE=$(stat -f%z "$DEST" 2>/dev/null || stat --printf="%s" "$DEST" 2>/dev/null)
            if [ "$SIZE" -gt 100000000 ]; then
                echo "  OK (${SIZE} bytes)" | tee -a "$LOG_FILE"
            else
                echo "  WARNING: File too small (${SIZE} bytes), may be incomplete" | tee -a "$LOG_FILE"
                FAILED=$((FAILED + 1))
            fi
        else
            echo "  FAILED: File not found after download" | tee -a "$LOG_FILE"
            FAILED=$((FAILED + 1))
        fi
    done
done

echo "" | tee -a "$LOG_FILE"
echo "==============================" | tee -a "$LOG_FILE"
echo "Download complete!" | tee -a "$LOG_FILE"
echo "End time: $(date)" | tee -a "$LOG_FILE"
echo "Total: $COUNT, Failed: $FAILED" | tee -a "$LOG_FILE"
echo "==============================" | tee -a "$LOG_FILE"
