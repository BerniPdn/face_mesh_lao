# Compute repeated bootstrap AUC for all strategies

# BASELINE:
python repeated_bootstrap_auc.py \
    --folders results/unimodal__* \
    --output_file downstream_analysis/repeated_bootstrap_auc/repeated_bootstrap_auc.tsv

# WITHIN GENDER:
python repeated_bootstrap_auc.py \
    --folders results_within_gender/unimodal__* \
    --output_file downstream_analysis/repeated_bootstrap_auc/repeated_bootstrap_auc_within_gender.tsv

# CROSS GENDER:
python repeated_bootstrap_auc.py \
    --folders results_cross_gender/unimodal__* \
    --output_file downstream_analysis/repeated_bootstrap_auc/repeated_bootstrap_auc_cross_gender.tsv


# Calculate gender bias once the repeated AUC results are available for all strategies
python calculate_gender_bias.py \
    --baseline_file downstream_analysis/repeated_bootstrap_auc/repeated_bootstrap_auc.tsv \
    --within_file downstream_analysis/repeated_bootstrap_auc/repeated_bootstrap_auc_within_gender.tsv \
    --cross_file downstream_analysis/repeated_bootstrap_auc/repeated_bootstrap_auc_cross_gender.tsv \
    --output_file downstream_analysis/gender_bias/gender_bias_single_modalities.tsv
