#!/bin/bash
# Download LoRa Dataset Day1/Device1~Device10
# 2 parallel streams with resume support, ~15GB total
# Estimated time: ~6-7 hours at ~130KB/s per stream

BASE_URL="https://research.engr.oregonstate.edu/hamdaoui/RFFP-dataset/LoRa-Dataset/Diff_Days_Outdoor_Setup/Day1"
SAVE_DIR="/Users/huzhexin/Desktop/ProSSL/data/lora_raw/Day1"
LOG_FILE="/Users/huzhexin/Desktop/ProSSL/download_progress.log"

echo "=== LoRa Dataset Download ===" | tee "$LOG_FILE"
echo "Target: Day1/Device1~Device10 (100 files, ~15GB)" | tee -a "$LOG_FILE"
echo "Speed: ~130KB/s per stream, 2 parallel" | tee -a "$LOG_FILE"
echo "Start: $(date)" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

download_batch() {
    local devices="$1"
    for device in $devices; do
        for iq in $(seq 1 10); do
            local url="${BASE_URL}/Device${device}/IQ_${iq}.dat"
            local dest="${SAVE_DIR}/Device${device}/IQ_${iq}.dat"
            
            # Skip if already complete (>150MB)
            if [ -f "$dest" ]; then
                local size=$(stat -f%z "$dest" 2>/dev/null)
                if [ "$size" -gt 150000000 ]; then
                    echo "[SKIP] Device${device}/IQ_${iq}.dat (${size}B)" >> "$LOG_FILE"
                    continue
                fi
            fi
            
            echo "[DL] Device${device}/IQ_${iq}.dat $(date '+%H:%M:%S')" >> "$LOG_FILE"
            
            # Download with resume, retry, and generous timeout (30min per file)
            curl -L -C - --retry 5 --retry-delay 10 --connect-timeout 30 --max-time 1800 -o "$dest" "$url" 2>/dev/null
            
            if [ -f "$dest" ]; then
                local size=$(stat -f%z "$dest" 2>/dev/null)
                if [ "$size" -gt 150000000 ]; then
                    echo "[OK] Device${device}/IQ_${iq}.dat (${size}B)" >> "$LOG_FILE"
                else
                    echo "[PARTIAL] Device${device}/IQ_${iq}.dat (${size}B, retrying...)" >> "$LOG_FILE"
                    # Retry once more with resume
                    curl -L -C - --retry 3 --retry-delay 10 --connect-timeout 30 --max-time 1800 -o "$dest" "$url" 2>/dev/null
                    local size2=$(stat -f%z "$dest" 2>/dev/null)
                    echo "[RETRY] Device${device}/IQ_${iq}.dat (${size2}B)" >> "$LOG_FILE"
                fi
            else
                echo "[FAIL] Device${device}/IQ_${iq}.dat" >> "$LOG_FILE"
            fi
        done
        echo "[DEVICE DONE] Device${device} $(date '+%H:%M:%S')" >> "$LOG_FILE"
    done
}

# Stream 1: Device 1-5, Stream 2: Device 6-10 (in parallel)
download_batch "1 2 3 4 5" &
PID1=$!
download_batch "6 7 8 9 10" &
PID2=$!

echo "Stream 1 (Device1-5) PID: $PID1" >> "$LOG_FILE"
echo "Stream 2 (Device6-10) PID: $PID2" >> "$LOG_FILE"

wait $PID1
wait $PID2

echo "" >> "$LOG_FILE"
echo "=== Download Complete ===" >> "$LOG_FILE"
echo "End: $(date)" >> "$LOG_FILE"

# Verification
COMPLETE=0
INCOMPLETE=0
for device in $(seq 1 10); do
    for iq in $(seq 1 10); do
        dest="${SAVE_DIR}/Device${device}/IQ_${iq}.dat"
        if [ -f "$dest" ]; then
            size=$(stat -f%z "$dest" 2>/dev/null)
            if [ "$size" -gt 150000000 ]; then
                COMPLETE=$((COMPLETE + 1))
            else
                INCOMPLETE=$((INCOMPLETE + 1))
                echo "[INCOMPLETE] Device${device}/IQ_${iq}.dat ($size)" >> "$LOG_FILE"
            fi
        else
            INCOMPLETE=$((INCOMPLETE + 1))
            echo "[MISSING] Device${device}/IQ_${iq}.dat" >> "$LOG_FILE"
        fi
    done
done
echo "" >> "$LOG_FILE"
echo "RESULT: Complete=$COMPLETE/100, Failed=$INCOMPLETE" | tee -a "$LOG_FILE"
