#!/bin/bash

if [ "$#" -eq 1 ] && [ "$1" != "within_gender" ] && [ "$1" != "cross_gender" ]; then
    echo "Invalid parameter. Use either 'within_gender' or 'cross_gender' or nothing."
    exit 1
fi

experiment_name=""
if [ "$#" -eq 1 ]; then
    experiment_name="_$1"
fi

run() {
    local config="$1"
    local log="$2"

    # if log folder doesn't exist, create it
    mkdir -p "$(dirname "$log")"

    echo "Running: $config → $log"
    python main.py -c "$config" -l "$log"
}

# Define a function for each block of facemesh muscle movement experiments
run_facemesh_single_set() {
    run "./configs/facemesh_muscle_movement${experiment_name}/facemesh_muscle_movement_hoi.yaml" "./logs/facemesh_muscle_movement${experiment_name}_hoi.log"
    run "./configs/facemesh_muscle_movement${experiment_name}/facemesh_muscle_movement_psd_10.yaml" "./logs/facemesh_muscle_movement${experiment_name}_psd_10.log"
    run "./configs/facemesh_muscle_movement${experiment_name}/facemesh_muscle_movement_connectivity_10.yaml" "./logs/facemesh_muscle_movement${experiment_name}_connectivity_10.log"
}

run_facemesh_tuples_set() {
    run "./configs/facemesh_muscle_movement${experiment_name}/facemesh_muscle_movement_connectivity+psd_10.yaml" "./logs/facemesh_muscle_movement${experiment_name}_connectivity+psd_10.log"
    run "./configs/facemesh_muscle_movement${experiment_name}/facemesh_muscle_movement_connectivity+hoi_10.yaml" "./logs/facemesh_muscle_movement${experiment_name}_connectivity+hoi_10.log"
    run "./configs/facemesh_muscle_movement${experiment_name}/facemesh_muscle_movement_psd+hoi_10.yaml" "./logs/facemesh_muscle_movement${experiment_name}_psd+hoi_10.log"
}

run_facemesh_fullset() {
    run "./configs/facemesh_muscle_movement${experiment_name}/facemesh_muscle_movement_connectivity+psd+hoi_10.yaml" "./logs/facemesh_muscle_movement${experiment_name}_connectivity+psd+hoi_10.log"
}

# Define a function for each block of text language experiments
run_text_language_single_set() {
    run "./configs/text_language${experiment_name}/text_language_coherence.yaml" "./logs/text_language${experiment_name}_coherence.log"
    run "./configs/text_language${experiment_name}/text_language_fluence.yaml" "./logs/text_language${experiment_name}_fluence.log"
    run "./configs/text_language${experiment_name}/text_language_speechgraph.yaml" "./logs/text_language${experiment_name}_speechgraph.log"
}

run_text_language_tuples_set() {
    run "./configs/text_language${experiment_name}/text_language_coherence+fluence.yaml" "./logs/text_language${experiment_name}_coherence+fluence.log"
    run "./configs/text_language${experiment_name}/text_language_coherence+speechgraph.yaml" "./logs/text_language${experiment_name}_coherence+speechgraph.log"
    run "./configs/text_language${experiment_name}/text_language_fluence+speechgraph.yaml" "./logs/text_language${experiment_name}_fluence+speechgraph.log"
}

run_text_language_triplets_set() {
    run "./configs/text_language${experiment_name}/text_language_coherence+fluence+speechgraph.yaml" "./logs/text_language${experiment_name}_coherence+fluence+speechgraph.log"
}

# Run the experiments for facemesh muscle movement
run_facemesh_single_set
run_facemesh_tuples_set
run_facemesh_fullset

# Run the experiments for text language
run_text_language_single_set
run_text_language_tuples_set
run_text_language_triplets_set