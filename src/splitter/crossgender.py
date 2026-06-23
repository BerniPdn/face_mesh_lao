from sklearn.model_selection import GroupKFold
from sklearn.utils import resample
import numpy as np


def create_sets(params, dataset, seed=42):
    """
    Create a split of the dataset based on the gender so that the model is trained 
    in one gender and tested in the other.
    
    """
    
    rng = np.random.default_rng(seed)

    # Generate a subset of the dataset with only one row per participant and keeping the group information for each participant
    subset = dataset.drop_duplicates(subset=['participant_id'], keep='first')[['participant_id', 'gender', 'diagnostic']]
    subset = subset.reset_index(drop=True)

    # stratified bootstrap keeps class balance roughly intact
    idx = resample(
        np.arange(len(subset)),
        replace=True,
        stratify=subset['diagnostic'].to_numpy(),
        random_state=rng.integers(0, 2**32-1)
    )
    #sampled_subset = subset.iloc[idx]
    sampled_subset = subset.iloc[idx]
    

    X = sampled_subset['participant_id'].to_numpy()
    y = sampled_subset['diagnostic'].to_numpy()
    genders = sampled_subset['gender'].to_numpy()

    skf = GroupKFold(n_splits=2, shuffle=True, random_state=seed)
    splits = []
    for train, test in skf.split(X, y, groups=genders):
        # Get the participant ID for each fold provided by the StratifiedKFold
        splits.append({
            'train': X[train].tolist(), 
            'test': X[test].tolist()
        })      

    return splits
