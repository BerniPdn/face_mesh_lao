from dotenv import load_dotenv
import os
from pathlib import Path
import glob
from argparse import ArgumentParser

from utils import repeated_bootstrap_auc_from_files


default_triggers = ['cookie-jar', 'fireman']

def main(base_path,
         folders,
         output_file,
         triggers,
         n_bootstraps):

    patterns = [
        str(base_path / f'{folder}/repeat_*/config.yaml')
        for folder in folders
    ]

    print('Using patterns:\n', '\n'.join(patterns))

    all_files = [list(glob.glob(pattern)) for pattern in patterns]
    all_files = [item for sublist in all_files for item in sublist]

    print(f'Found {len(all_files)} files for analysis from the following experiments.')
    all_experiment_folders = sorted({Path(file).parent.parent for file in all_files}, key=lambda x: x.name)
    for folder in all_experiment_folders:
        print(folder)

    df_results = repeated_bootstrap_auc_from_files(all_files, triggers, base_path, n_bootstraps=n_bootstraps)

    # Save results
    output_file = base_path / output_file
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df_results.to_csv(output_file, sep='\t', index=False)


if __name__ == '__main__':
    parser = ArgumentParser(
        description='Run repeated bootstrap AUC analysis for single modalities.'
    )
    parser.add_argument('--folders',
                        type=str,
                        help='The named folders (pattern for glob) with the corresponding results to analyze.',
                        nargs='+')
    parser.add_argument('--output_file', '-o',
                        type=str,
                        help='Output file path for the results.')
    parser.add_argument('--triggers',
                        type=str,
                        help='The triggers to analyze.',
                        nargs='+',
                        default=default_triggers)
    parser.add_argument('--n_bootstraps',
                        type=int,
                        default=100,
                        help='Number of bootstrap iterations.')
    parser.add_argument('--env_file',
                        type=str,
                        default='../.env',
                        help='Path to the .env file. Defaults to "../.env".')

    args = parser.parse_args()

    # load .env file
    load_dotenv(dotenv_path=args.env_file)
    base_path = Path(os.getenv('BASE_PATH'))

    main(base_path,
         args.folders,
         args.output_file,
         args.triggers,
         args.n_bootstraps)