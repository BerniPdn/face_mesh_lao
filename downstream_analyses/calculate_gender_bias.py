from dotenv import load_dotenv
from pathlib import Path
import pandas as pd
from argparse import ArgumentParser
import os

from bootstrap_tests import two_samples_bootstrap_test
from joblib import Parallel, delayed

def calculate_metrics(df, strategy):
    print(f'Calculating metrics for strategy: {strategy}')
    
    def calculate_metric_feature_set_trigger(df_set, feature_set, trigger):
        auc_female = df_set[df_set['gender'] == 'female']['auc']
        auc_male = df_set[df_set['gender'] == 'male']['auc']
        auc_all = df_set[df_set['gender'] == 'all']['auc']

        diff_obs, p_value = two_samples_bootstrap_test(auc_female, auc_male)

        return {
            'strategy': strategy,
            'feature_set': feature_set,
            'trigger': trigger,
            'gender_bias': diff_obs,
            'gender_bias_pval': p_value,
            'all_mean_auc': auc_all.mean(),
            'female_mean_auc': auc_female.mean(),
            'male_mean_auc': auc_male.mean()
        }

    rows = Parallel(n_jobs=-1)(
        delayed(calculate_metric_feature_set_trigger)(df_set, feature_set, trigger)
        for (feature_set, trigger), df_set in df.groupby(['feature_set', 'trigger'])
    )

    return pd.DataFrame(rows)

def main(base_path, baseline_file, within_file, cross_file, output_file):

    result_file_baseline = base_path / baseline_file
    result_file_within_gender = base_path / within_file
    result_file_cross_gender = base_path / cross_file

    # Baseline
    df_baseline = pd.read_csv(result_file_baseline, sep='\t')
    df_baseline['strategy'] = 'baseline'
    
    # Within
    df_within = pd.read_csv(result_file_within_gender, sep='\t')
    df_within['strategy'] = 'within'

    # Cross
    df_cross = pd.read_csv(result_file_cross_gender, sep='\t')
    df_cross['strategy'] = 'cross'

    # Calculate gender bias
    df = pd.concat([
        calculate_metrics(df_baseline, 'baseline'),
        calculate_metrics(df_within, 'within'),
        calculate_metrics(df_cross, 'cross')
    ])

    output_file = base_path / output_file
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, sep='\t', index=False)


if __name__ == '__main__':
    parser = ArgumentParser(description='Run bootstraped gender difference of means and all genders auc mean.')
    parser.add_argument('--baseline_file',
                        type=str,
                        default='results_analyses/repeated_bootstrap_auc_single_modalities.tsv',
                        help='Path to the baseline results file.')
    parser.add_argument('--within_file',
                        type=str,
                        default='results_analyses/repeated_bootstrap_auc_single_modalities_within_gender.tsv',
                        help='Path to the within gender results file.')
    parser.add_argument('--cross_file',
                        type=str,
                        default='results_analyses/repeated_bootstrap_auc_single_modalities_cross_gender.tsv',
                        help='Path to the cross gender results file.')
    parser.add_argument('--output_file',
                        type=str,
                        required=True,
                        help='Output file path for the results.')
    parser.add_argument('--env_file',
                        type=str,
                        default='../.env',
                        help='Path to the .env file. Defaults to "../.env".')
    
    args = parser.parse_args()

    load_dotenv(dotenv_path=args.env_file)
    base_path = Path(os.getenv('BASE_PATH'))

    main(base_path,
        baseline_file=args.baseline_file,
        within_file=args.within_file,
        cross_file=args.cross_file,
        output_file=args.output_file
    )