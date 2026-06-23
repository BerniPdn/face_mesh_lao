import joblib
import glob
import yaml
import re
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score
from sklearn.utils import resample # needs scikit-learn ≥ 1.2 for 'stratify'

from tqdm import tqdm
from joblib import Parallel, delayed

baremo_tests = {
    'memory': [
        'ravlt_inm',
        'ravlt_dif',
        'ravlt_rec',
        'benson_dif'
    ],
    'language': [
        'bnt',
        'flu_animales'
    ],
    'attention': [
        'dig_dir',
        'dig_inv',
        'tmt_a',
        'clave_num'
    ],
    'executive_functions': [
        'flu_p',
        'tmt_b',
        'fab'
    ],
    'visuospatial': [
        'benson_copia',
        'reloj'
    ],
    'compuestos': [
        'compuesto_memory',
        'compuesto_attention',
        'compuesto_executive_functions',
        'compuesto_language',
        'compuesto_global'
    ],
    'inclusion_criteria': [
        'craft_inm_t',
        'craft_inm_p',
        'craft_dif_t',
        'craft_dif_p',
        'CDR'
    ],
    'neuropsychiatric': [
        'hads_ansiedad',
        'hads_depresion',
        'mmq'
    ]
}

COLUMNS = [
    'id',
    'label',
    'predict_0',
    'predict_1',
    'predict',
    'gender',
    'fold'
]

def load_features(file_path):
    df = pd.read_pickle(file_path)
    feature_names = df['feature_names'].iloc[0]
    
    msg = (
        'Feature names is a string instead of an '
        'array of strings. Refactor the data before continuing'
    )
    assert not isinstance(feature_names, str), msg
    
    df_metadata = df[['participant_id', 'trigger', 'diagnostic']].copy()
    
    
    df_features = pd.DataFrame(df['feature_values'].tolist(),
                               index=df.index,
                               columns=feature_names)

    df_features = pd.concat([df_metadata, df_features], axis=1)

    return df_features, feature_names

def obtain_aligned_data(df_baremo, df_features, baremo_cols, feature_cols):

    df = (
        df_baremo
            .merge(df_features, on="participant_id", how="inner")
    )

    df_baremo_aligned = df[baremo_cols].copy().to_numpy()
    df_features_aligned = df[feature_cols].copy().to_numpy()

    return df_baremo_aligned, df_features_aligned

def bootstraping_auc(y_true, y_prob, n_bootstraps=100, random_state=42, max_iterations=10000):
    rng            = np.random.default_rng(random_state)
    boot_auc       = np.empty(n_bootstraps)
    valid_replicas = 0 # keep track of iterations we actually use

    for i in range(max_iterations):
        # stratified bootstrap keeps class balance roughly intact
        idx = resample(
            np.arange(len(y_true)),
            replace=True,
            stratify=y_true,
            random_state=rng.integers(0, 2**32-1)
        )
        # skip pathological draw (all-positive or all-negative)
        if len(np.unique(y_true[idx])) < 2:
            continue
        boot_auc[valid_replicas] = roc_auc_score(y_true[idx], y_prob[idx])
        valid_replicas += 1

        if valid_replicas >= n_bootstraps:
            break
    
    if valid_replicas < n_bootstraps:
        msg = (
            f"Warning: only {valid_replicas} valid bootstrap iterations were "
            f"performed out of {n_bootstraps} requested after "
            f"{max_iterations} iterations."
        )
        print(msg)
    
    return boot_auc[:valid_replicas]  # drop unused entries

def repeated_bootstrap_auc_from_files(all_files, valid_triggers, base_path, n_bootstraps=100):

    def process_config_file(config_file):
        local_results = []
        with open(config_file, 'r') as stream:
            config = yaml.load(stream, Loader=yaml.Loader)

        # General file information
        trigger = config['trigger']
        modality = config.get('modality', None)
        feature_name = config.get('feature_name', None)
        repeat = config['repeat']

        # get feature set/s
        feature_set = []
        for feature in config['features']:
            set_name = feature.get('feature_set', [])
            if isinstance(set_name, list):
                set_name = '+'.join(set_name)
            elif pd.isna(set_name):
                set_name = ''

            feature_set.append(
                feature['name'] + '=' + set_name
            )

        feature_set = ' - '.join(fs.strip('=') for fs in feature_set)

        # Load results
        df_repeat = []
        experiment_path = Path(base_path) / Path(config['experiment_path']).relative_to(config['base_path'])
        for results_path in glob.glob(str(experiment_path) + '/fold-*_results.pkl'):
            fold = re.search(r'fold-(\d+)_results', results_path).group(1)
            results = joblib.load(results_path)
            # filter results where first column is not test and remove first column
            results = results[results[:,0] == 'test'][:,1:]
            results = np.column_stack((results, [fold]*len(results)))
            df_repeat.append(results)

        df_repeat = np.concatenate(df_repeat)
        columns = COLUMNS.copy()
        if df_repeat.shape[1] == 6:
            columns = columns[:4] + columns[5:]

        df_repeat = pd.DataFrame(df_repeat, columns=columns)
        df_repeat['predict_1'] = df_repeat['predict_1'].astype(float)
        df_repeat['label'] = df_repeat['label'].astype(float)

        # Compute bootstraped AUC by gender
        for gender, df_repeat_gender in df_repeat.groupby('gender'):
            aucs = bootstraping_auc(df_repeat_gender['label'].to_numpy(),
                                    df_repeat_gender['predict_1'].to_numpy(),
                                    n_bootstraps=n_bootstraps)
            for auc in aucs:
                local_results.append({
                    'gender': gender,
                    'trigger': trigger,
                    'modality': modality,
                    'feature_set': feature_set,
                    'feature_name': feature_name,
                    'repeat': repeat,
                    'auc': auc,
                })

        # Compute bootstraped AUC overall
        aucs = bootstraping_auc(df_repeat['label'].to_numpy(),
                                df_repeat['predict_1'].to_numpy(),
                                n_bootstraps=n_bootstraps)
        for auc in aucs:
            local_results.append({
                'gender': 'all',
                'trigger': trigger,
                'modality': modality,
                'feature_set': feature_set,
                'feature_name': feature_name,
                'repeat': repeat,
                'auc': auc,
            })
        return local_results

    # Process files in parallel and flatten the results list
    results = Parallel(n_jobs=-1)(delayed(process_config_file)(config_file) for config_file in tqdm(all_files, desc='Processing files'))
    df_results = [item for sublist in results for item in sublist]

    # Create DataFrame
    df_results = pd.DataFrame(df_results)
    df_results = df_results.sort_values(by=['modality','feature_name'], ascending=False)

    # Rename genders
    df_results['gender'] = df_results['gender'].replace({
        '0': 'female', 0: 'female',
        '1': 'male', 1: 'male'
    })
    
    # Filter not used triggers just in case
    df_results = df_results[df_results['trigger'].isin(valid_triggers)]

    return df_results