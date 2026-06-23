import numpy as np

from src.utils import check_duplicates

def aggregate_features(dataset):
    '''
    Aggregates features extracted from different sources
    '''

    def aggregate_feature_values(x):
        return np.mean(np.stack(x), axis=0)
    
    columns_to_group = ['participant_id', 'trigger', 'feature_modality', 'feature_name']
    aggregations_functions = {c: 'first' for c in set(dataset.columns) - set(columns_to_group)}
    aggregations_functions['feature_values'] = aggregate_feature_values
    aggregations_functions['start'] = list
    aggregations_functions['end'] = list
    agregated_dataset = dataset.groupby(columns_to_group).agg(aggregations_functions).reset_index()
    
    check_duplicates(['participant_id', 'trigger', 'feature_modality', 'feature_name'], agregated_dataset)
    return agregated_dataset
