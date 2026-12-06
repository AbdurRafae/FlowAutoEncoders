#!/bin/bash

#####################################################################################
## Usage
# chmod +x run_experiments.sh

# # Run with default configuration (loss weights and latent dims as defined in script)
# ./run_tabular_experiments.sh

#######################################################################################

# Add cleanup function for interrupt signals
cleanup() {
    echo "Received interrupt signal. Cleaning up..."
    # Kill all child processes
    pkill -P $$  # Kill only processes started by this script
    exit 0
}

trap cleanup SIGINT SIGTERM

# ===== CONFIGURATION SECTION =====
DEVICES=(1)  # Use GPUs 3 and 4
BASE_CMD='python -m lightning_trainable.launcher.fit /configs/bottle_neck/tabular/tabular.yaml /configs/bottle_neck/tabular/tabular-power.yaml' 

# Loss weights and latent dims to test
LOSS_WEIGHTS=(0.2 0.5 1 2 4 8 16 24 32 48 64 96 128 256 0.2 0.5 1 2 4 8 16 24 32 48 64 96 128 256 0.2 0.5 1 2 4 8 16 24 32 48 64 96 128 256) #(1 2 4 8 16 24 32 48 1 2 4 8 16 24 32 48 )
LATENT_DIMS=(1 2 3 4 5 6)


# Base directory for logs and outputs
BASE_DIR='tabular_ablation/power'

LOG_DIR="lightning_logs/${BASE_DIR}"

# Maximum number of concurrent experiments running at once
MAX_CONCURRENT=6
# ================================

# Create base directory if it doesn't exist
mkdir -p "$LOG_DIR"


# Function to run experiments with concurrency control
run_experiments() {
    local devices_config=("$@")
    local num_devices=${#devices_config[@]}
    local total_runs=$((${#LOSS_WEIGHTS[@]} * ${#LATENT_DIMS[@]}))
    local timestamp
    timestamp=$(date +"%Y%m%d_%H%M%S")
    local running_jobs=0
    local pids=()
    
    echo "========================================="
    echo "Experiment started at: $timestamp"
    if [[ $num_devices -eq 1 ]]; then
        echo "Running all experiments on device ${devices_config[0]}"
    else
        echo "Running experiments across ${num_devices} devices (${devices_config[*]})"
    fi
    echo "Total runs: $total_runs"
    echo "Loss weights: ${LOSS_WEIGHTS[*]}"
    echo "Latent dims: ${LATENT_DIMS[*]}"
    echo "Max concurrent experiments: $MAX_CONCURRENT"
    echo "Log directory: $LOG_DIR"
    echo "========================================="
    
    # Create a temporary directory for job control
    local job_counter=0
    
    # Nested loops: outer loop over loss weights, inner loop over latent dims
    for loss_weight in "${LOSS_WEIGHTS[@]}"; do
        for latent_dim in "${LATENT_DIMS[@]}"; do
            ((job_counter++))
            
            # Calculate device index
            local device_idx=$(((job_counter - 1) % num_devices))
            local device=${devices_config[$device_idx]}
            
            # Create experiment name and log file
            local experiment_name
            experiment_name="${BASE_DIR}/latent_${latent_dim}/loss_${loss_weight}"
            local log_file
            log_file="${LOG_DIR}/latent_${latent_dim}/loss_${loss_weight}/${timestamp}.log"
            mkdir -p "${LOG_DIR}/latent_${latent_dim}/loss_${loss_weight}"
            
            echo "[$job_counter/$total_runs] Starting: loss_weight=${loss_weight}, latent_dim=${latent_dim} on GPU ${device}"
            echo "  Logging to: $log_file"
            
            # Launch experiment in background
            (
                CUDA_VISIBLE_DEVICES=$device $BASE_CMD \
                    loss_weights.noisy_reconstruction="${loss_weight}" \
                    models.0.latent_dim="${latent_dim}" \
                    models.1.latent_dim="${latent_dim}" \
                    --name "${experiment_name}" \
                    2>&1 | tee "$log_file"
            ) &
            
            local pid=$!
            pids+=($pid)
            running_jobs=$((running_jobs + 1))
            
            # If we've reached max concurrent jobs, wait for one to finish
            if [[ $running_jobs -ge $MAX_CONCURRENT ]]; then
                echo "  Reached max concurrent ($MAX_CONCURRENT). Waiting for a job to complete..."
                wait -n  # Wait for any child process to complete
                running_jobs=$((running_jobs - 1))
            fi
        done
    done
    
    # Wait for all remaining background jobs to complete
    echo "Waiting for all remaining experiments to complete..."
    wait
    echo "========================================="
    echo "All $total_runs experiments completed successfully!"
    echo "Logs saved in: $LOG_DIR"
    echo "========================================="
}

# Determine device configuration
if [[ -z "${DEVICES[*]}" ]]; then
    echo "ERROR: Please configure DEVICES in the script or provide via -d option"
    exit 1
fi

# Check if DEVICES is an array or a scalar
if [[ "$(declare -p DEVICES 2>/dev/null)" =~ "declare -a" ]]; then
    run_experiments "${DEVICES[@]}"
else
    run_experiments "$DEVICES"
fi