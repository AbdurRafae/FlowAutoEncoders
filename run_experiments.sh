#!/bin/bash


#####################################################################################
## Usage
# chmod +x run_experiments.sh

# # For the configured version (edit DEVICES and LOSS_WEIGHTS in script):
# ./run_experiments.sh

# # For the command-line version:
# ./run_experiments.sh -d 3 -l 1,2,3,4,5,6 -n 'tabular_case/gas_v1/under/'
# ./run_experiments.sh -d 3,4 -l 1..12 -n 'tabular_case/gas_v1/under/' -p 2

#######################################################################################
# ===== CONFIGURATION SECTION =====
# Option A: Single device (const)
# DEVICES=3
#!/bin/bash

# Add this at the beginning of your script
cleanup() {
    echo "Received interrupt signal. Cleaning up..."
    # Kill all child processes
    pkill -P $$  # Kill only processes started by this script
    exit 0
}

trap cleanup SIGINT SIGTERM

# Rest of your script...

# Option B: Device list (will cycle through devices)
DEVICES=(4)  # Use GPUs 3 and 4
# Base command (without loss weight and name suffix)
#CUDA_VISIBLE_DEVICES=1 python -m lightning_trainable.launcher.fit config_yaml --name "experiment_name"
BASE_CMD='python -m lightning_trainable.launcher.fit /configs/full_dim/dw4.yaml'
#BASE_CMD='python -m lightning_trainable.launcher.fit /configs/bottle_neck/tabular/tabular.yaml /configs/bottle_neck/tabular/tabular-gas.yaml' 
#BASE_CMD='python -m lightning_trainable.launcher.fit /configs/bottle_neck/pythae/celeba_resnet.yaml' 


# Loss weights to test
LOSS_WEIGHTS=(10 10)  # (1 2 4 8 12 15 20 25 30 40)

# Base directory for logs and outputs
BASE_DIR='NAE/dw4/dual' 
#BASE_DIR='tabular_case/gas_silu'
#BASE_DIR='test/enc' #'celeba_fif_final/latent/nae/silu_smoll'

LOG_DIR="lightning_logs/${BASE_DIR}"


# Create base directory if it doesn't exist
mkdir -p "$LOG_DIR"

# Function to run experiments
run_experiments() {
    local devices_config=("$@")
    local num_devices=${#devices_config[@]}
    local num_runs=${#LOSS_WEIGHTS[@]}
    local timestamp
    timestamp=$(date +"%Y%m%d_%H%M%S")
    
    echo "========================================="
    echo "Experiment started at: $timestamp"
    if [[ $num_devices -eq 1 ]]; then
        echo "Running all experiments on device ${devices_config[0]}"
    else
        echo "Running experiments across ${num_devices} devices (${devices_config[@]})"
    fi
    echo "Total runs: $num_runs"
    echo "Loss weights: ${LOSS_WEIGHTS[@]}"
    echo "Log directory: $LOG_DIR"
    echo "========================================="
    
    for i in "${!LOSS_WEIGHTS[@]}"; do
        local loss_weight=${LOSS_WEIGHTS[$i]}
        local experiment_name="${BASE_DIR}/loss_${loss_weight}"
        
        # Create log file with timestamp and loss weight
        local log_file="${LOG_DIR}/loss_${loss_weight}/${timestamp}.log"
        mkdir -p "${LOG_DIR}/loss_${loss_weight}"
        
        if [[ $num_devices -eq 1 ]]; then
            # Single device mode
            local device=${devices_config[0]}
            echo "[$((i+1))/$num_runs] Running loss_weight=${loss_weight} on GPU ${device}"
            echo "  Logging to: $log_file"
            
            # Redirect stdout and stderr to log file, run in background
            CUDA_VISIBLE_DEVICES=$device $BASE_CMD loss_weights.noisy_reconstruction="${loss_weight}" --name "${experiment_name}"  2> "$log_file" &
        else
            # Multi-device mode - cycle through devices
            local device_idx=$((i % num_devices))
            local device=${devices_config[$device_idx]}
            echo "[$((i+1))/$num_runs] Running loss_weight=${loss_weight} on GPU ${device} (device ${device_idx+1}/${num_devices})"
            echo "  Logging to: $log_file"
            
            # Redirect stdout and stderr to log file, run in background
            CUDA_VISIBLE_DEVICES=$device $BASE_CMD loss_weights.noisy_reconstruction="${loss_weight}" --name "${experiment_name}" 2> "$log_file" &
        fi
    done
    
    # Wait for all background jobs to complete
    wait
    echo "========================================="
    echo "All experiments completed successfully!"
    echo "Logs saved in: $BASE_DIR"
    echo "========================================="
}

# Determine device configuration
if [[ -z "$DEVICES" ]]; then
    echo "ERROR: Please configure DEVICES in the script"
    exit 1
fi

# Check if DEVICES is an array or a scalar
if [[ "$(declare -p DEVICES 2>/dev/null)" =~ "declare -a" ]]; then
    run_experiments "${DEVICES[@]}"
else
    run_experiments "$DEVICES"
fi