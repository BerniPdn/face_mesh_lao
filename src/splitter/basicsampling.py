from sklearn.model_selection import StratifiedKFold


def create_sets(params, dataset, seed=42):

    group_columns = ['diagnostic', 'gender']

    # Generate a subset of the dataset with only one row per participant and keeping the group information for each participant
    dataset['split_value'] = dataset.apply(lambda x: '-'.join([str(x[col]) for col in group_columns]), axis=1) 
    subset = dataset.drop_duplicates(subset=['participant_id'], keep='first')[['participant_id', 'split_value']] 

    X = subset['participant_id'].to_numpy()
    y = subset['split_value'].to_numpy()

    # By doing a 5 fold, we know that the test sets are around 20% different more or less
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    splits = []
    for train, test in skf.split(X, y):
        # Get the participant ID for each fold provided by the StratifiedKFold
        splits.append({
            'train': X[train].tolist(), 
            'test': X[test].tolist()
        })      

    return splits
