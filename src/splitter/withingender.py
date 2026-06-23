from sklearn.model_selection import StratifiedKFold


def create_sets(params, dataset, seed=42):
    """
    Create a stratified split of the dataset based
    
    The split creates 2 stratified split of the dataset, one for each gender. Then
    The model is trained/tested allays in a same gender. 
    """

    splits = []
    for _, group in dataset.groupby('gender'):
        # Generate a subset of the dataset with only one row per participant
        subset = group.drop_duplicates(subset=['participant_id'], keep='first')[['participant_id', 'diagnostic']]

        X = subset['participant_id'].to_numpy()
        y = subset['diagnostic'].to_numpy()

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for train, test in skf.split(X, y):
            # Get the participant ID for each fold provided by the StratifiedKFold
            splits.append({
                'train': X[train].tolist(), 
                'test': X[test].tolist()
            })

    return splits