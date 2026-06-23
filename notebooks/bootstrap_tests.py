import numpy as np
import yaml
from pathlib import Path
import pandas as pd
import joblib
import glob
import re
from tqdm import tqdm
from joblib import Parallel, delayed

from sklearn.metrics import roc_auc_score
from sklearn.utils import resample # needs scikit-learn ≥ 1.2 for 'stratify'


def two_samples_bootstrap_test(x1: np.ndarray,
                               x2: np.ndarray,
                               n_boot: int = 10_000,
                               random_state: int = 123):
    """
    Bootstrap test for the difference in means between two groups.
    The test is two-sided and the null hypothesis is that the mean of group 1
    is equal to the mean of group 2. (Adapted from Alg. 16.1)

    Returns
    -------
    diff_obs  : float   # observed mean difference (x1 - x2)
    p_value   : float   # two-sided achieved significance level (ASL)
    """
    rng = np.random.default_rng(random_state)
    n_f, n_m = len(x1), len(x2)
    diff_obs = x1.mean() - x2.mean()

    pool = np.concatenate([x1, x2])
    boot_diff = np.empty(n_boot)

    for b in range(n_boot):
        idx = rng.integers(0, len(pool), size=n_f + n_m)
        a_star = pool[idx[:n_f]]
        b_star = pool[idx[n_f:]]
        boot_diff[b] = a_star.mean() - b_star.mean()

    p_value = (np.abs(boot_diff) >= np.abs(diff_obs)).mean()

    return diff_obs, p_value

def grouped_unpaired_bootstrap_test(x1: np.ndarray,
                                    x2: np.ndarray,
                                    groups_1: np.ndarray,
                                    groups_2: np.ndarray,
                                    n_boot: int = 10_000,
                                    random_state: int = 123):
    """
    Bootstrap test for difference in means between two independent group-level samples.
    
    Each input is grouped by its respective group variable.
    Null hypothesis: mean(grouped_x1) == mean(grouped_x2)
    
    Returns
    -------
    d       : float   # observed mean difference
    p-val   : float   # two-sided bootstrap p-value
    ci-95   : tuple   # 95% bootstrap percentile CI for difference
    """
    rng = np.random.default_rng(random_state)
    
    # Compute mean per group
    unique_1 = np.unique(groups_1)
    unique_2 = np.unique(groups_2)
    
    x1_group_means = np.array([x1[groups_1 == g].mean() for g in unique_1])
    x2_group_means = np.array([x2[groups_2 == g].mean() for g in unique_2])
    
    # Observed difference
    T_obs = x1_group_means.mean() - x2_group_means.mean()
    
    # Bootstrap
    T_star = np.empty(n_boot)
    for b in range(n_boot):
        sample_1 = rng.choice(x1_group_means, size=len(x1_group_means), replace=True)
        sample_2 = rng.choice(x2_group_means, size=len(x2_group_means), replace=True)
        T_star[b] = sample_1.mean() - sample_2.mean()
    
    # Two-sided p-value and CI
    p_value = (np.abs(T_star) >= np.abs(T_obs)).mean()
    ci_95 = np.percentile(T_star, [2.5, 97.5])
    
    return {'d': T_obs, 'p-val': p_value, 'ci-95': ci_95}

def grouped_paired_bootstrap_test(x1: np.ndarray,
                                  x2: np.ndarray,
                                  groups_1: np.ndarray,
                                  groups_2: np.ndarray,
                                  n_boot: int=10_000,
                                  random_state: int=123):
    """
    Two-sided bootstrap test for the difference in means between two paired groups.
    The null hypothesis is that x1 == x2 and the alternative is x1 != x2.
    The test uses the absolute mean difference.
    
    Returns
    -------
    d       : float   # observed absolute mean difference.
    p-val   : float   # two-sided bootstrap p-value.
    ci-95   : tuple   # 95% percentile CI for the absolute difference.
    """
    rng = np.random.default_rng(random_state)
    
    # Ensure groups_1 and groups_2 have the same unique elements
    unique_1 = np.sort(np.unique(groups_1))
    unique_2 = np.sort(np.unique(groups_2))
    assert np.array_equal(unique_1, unique_2), "groups_1 and groups_2 must have the same unique elements"
    
    # Compute per-group means for paired samples
    x1_means = np.array([x1[groups_1 == g].mean() for g in unique_1])
    x2_means = np.array([x2[groups_2 == g].mean() for g in unique_2])
    
    # Calculate observed absolute mean difference
    diffs = x1_means - x2_means
    T_obs = diffs.mean()
    
    # Center differences to simulate the null hypothesis (mean difference = 0)
    differences_centered = diffs - diffs.mean()
    n_d = len(differences_centered)
    
    # Bootstrap distribution of the absolute mean difference
    T_star = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.choice(n_d, size=n_d, replace=True)
        T_star[b] = differences_centered[idx].mean()
    
    # Two-sided p-value based on bootstraps
    p_value = (np.abs(T_star) >= np.abs(T_obs)).mean()
    ci_95   = np.percentile(T_star, [2.5, 97.5])
    
    return {'d': T_obs, 'p-val': p_value, 'ci-95': ci_95}

def one_sample_bootstrap_test(x: np.ndarray,
                              mu: float,
                              groups: np.ndarray,
                              n_boot: int=10_000,
                              random_state: int=123):
    """
    
    Bootstrap test for the mean of a group.
    The test is one-sided and the null hypothesis is that the mean of x is greater mu.
    The test assumes x are independent samples if no group or independent across groups if groups are provided.
    (addapted Alg. 16.1)    


    Returns
    -------
    d       : float   # observed grouped mean differenceca.
    p-val   : float   # one-sided achieved significance level (ASL)
    ci-95   : tuple   # 95 % percentile CI for the diff (non-studentised)
    """
    rng = np.random.default_rng(random_state)

    # Compute differences distribution to remove the group dependence and paired samples
    if groups is not None:
        x = np.array([x[groups == g].mean() for g in np.unique(groups)])

    T_obs = x.mean()
    x_h0 = x - (T_obs - mu)
    n_d = len(x_h0)

    # Compute the bootstraped distribution
    T_star = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.choice(n_d, size=n_d, replace=True)
        T_star[b] = x_h0[idx].mean()

    # Compute the statistics
    p_value = (T_star >= T_obs).mean()
    ci_95   = np.percentile(T_star, [2.5, 97.5])

    return {'d': T_obs - mu, 'p-val': p_value, 'ci-95': ci_95}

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

def repeated_bootstrap_auc_from_files(all_files, valid_triggers, base_path, n_bootstraps=100, columns=None):

    columns = columns or [
        'id', 'label',
        'predict_0', 'predict_1',
        'predict', 'gender', 'fold',
    ]

    def process_config_file(config_file):
        local_results = []
        with open(config_file, 'r') as stream:
            config = yaml.load(stream, Loader=yaml.Loader)
        
        # General file information
        trigger = config['trigger']
        modality = config.get('modality', None)
        feature_name = config.get('feature_name', None)
        repeat = config['repeat']
        
        print(modality, feature_name, repeat)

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
        df_repeat = pd.DataFrame(np.concatenate(df_repeat), columns=columns)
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