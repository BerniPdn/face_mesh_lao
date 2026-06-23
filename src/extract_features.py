import importlib

import pandas as pd

from src.utils import logger, check_columns, check_modality, check_duplicates

    
def from_yaml_to_df(params):
    df_feature_params = []
    for modality in params['features']:
        features_params = list(modality.values())[0]
        df = pd.DataFrame(features_params)
        df['modality'] = list(modality.keys())[0]
        df_feature_params.append(df)
    df_feature_params = pd.concat(df_feature_params)
    df_feature_params['cache'] = params['cache']
    return df_feature_params


def extract_features(params, dataset):
    # Get parameters
    cache = params.get('cache', False)

    # Define parameters
    params['feature_path'] = params.get('feature_path', params['base_path'] / 'features')
    params['feature_path'].mkdir(parents=True, exist_ok=True)

    df_feature_params = from_yaml_to_df(params)

    dataset['feature_values'] = None
    dataset['feature_values'] = dataset['feature_values'].astype(object)

    dataset['feature_names'] = None
    dataset['feature_names'] = dataset['feature_names'].astype(object)

    check_modality(df_feature_params, dataset.columns)

    # Define columns to check if features are already extracted
    required_columns = ['participant_id','trigger','chunk_index']

    extracted_features = []
    # Group extract features by modality
    n_modalities = 0
    for modality_name, df_modality_params in df_feature_params.groupby('modality'):
        modality_path = params['feature_path'] / modality_name
        modality_path.mkdir(parents=True, exist_ok=True)

        for i, feature_params in df_modality_params.iterrows():

            # Convert feature params to dict
            feature_params = feature_params[feature_params.notna()].to_dict()

            n_modalities += 1
            feature_name = feature_params["name"]
            logger.info(f'Extracting features using {modality_name}.{feature_name} modality')

            # Import feature module for name and function
            module = importlib.import_module(f"src.feature_extractors.{modality_name}.{feature_name}")
            feature_filename = getattr(module, f'get__{feature_name}__filename')(feature_params)

            df_feature_params.at[i, 'filename'] = feature_filename

            # If feature is already extracted, return it or complete the missing ones
            features_path = modality_path / f'{feature_filename}.pkl'
            if cache and features_path.exists():
                logger.info(f'Loading cached features for {modality_name}.{feature_name} from {features_path}')
                features = pd.read_pickle(features_path)

                # Remove possible persisted features that are not in the dataset
                to_keep_mask = features[required_columns].apply(tuple, axis=1).isin(dataset[required_columns].apply(tuple, axis=1))
                if (~to_keep_mask).any():
                    logger.warning(f'Removing features that are not in the dataset: {len(features[~to_keep_mask])}')
                    features = features[to_keep_mask]
                    features.to_pickle(features_path, protocol=4)

                # Check if the cached features are complete
                missing_entries = dataset[~dataset[required_columns].apply(tuple, axis=1).isin(features[required_columns].apply(tuple, axis=1))]
                if not missing_entries.empty:
                    logger.info(f'Cached features for {modality_name}.{feature_name} are incomplete, computing missing features')
                    missing_features = getattr(module, f'get__{feature_name}__features')(
                        df_dataset=missing_entries.copy(),
                        **feature_params
                    )
                    missing_features['feature_modality'] = modality_name
                    missing_features['feature_name'] = feature_filename

                    features = pd.concat([features, missing_features]).reset_index(drop=True)
                    check_duplicates(['participant_id','trigger','chunk_index'], features)
                    features.to_pickle(features_path, protocol=4)
            else:
                logger.info(f'path {features_path} does not exists')
                logger.info(f'Computing features for {modality_name}.{feature_name}')
                features = getattr(module, f'get__{feature_name}__features')(
                    df_dataset=dataset.copy(),
                    **feature_params
                )
                features['feature_modality'] = modality_name
                features['feature_name'] = feature_filename
                features.to_pickle(features_path, protocol=4)

            extracted_features.append(features)

    params['features'] = df_feature_params.to_dict('records')
    extract_features_df = pd.concat(extracted_features)
    check_columns({'feature_name','feature_values','feature_modality'}, extract_features_df.columns)
    check_duplicates(
        ['participant_id', 'trigger', 'chunk_index', 'feature_modality', 'feature_name'],
        extract_features_df,
    )
    return extract_features_df

def load_extracted_features(params):
    # Define parameters
    params['feature_path'] = params.get('feature_path', params['base_path'] / 'features')
    params['feature_path'].mkdir(parents=True, exist_ok=True)

    df_feature_params = from_yaml_to_df(params)

    extracted_features = []

    # Group extract features by modality
    n_modalities = 0
    for modality_name, df_modality_params in df_feature_params.groupby('modality'):
        modality_path = params['feature_path'] / modality_name
        modality_path.mkdir(parents=True, exist_ok=True)

        for i, feature_params in df_modality_params.iterrows():

            # Convert feature params to dict
            feature_params = feature_params[feature_params.notna()].to_dict()

            n_modalities += 1
            feature_name = feature_params["name"]
            logger.info(f'Extracting features using {modality_name}.{feature_name} modality')

            # Import feature module for name and function
            module = importlib.import_module(f"src.feature_extractors.{modality_name}.{feature_name}")
            feature_filename = getattr(module, f'get__{feature_name}__filename')(feature_params)

            df_feature_params.at[i, 'filename'] = feature_filename

            # If feature is already extracted, return it or complete the missing ones
            features_path = modality_path / f'{feature_filename}.pkl'
            assert features_path.exists(), f'feature path {features_path} does not exists' 

            logger.info(f'Loading cached features for {modality_name}.{feature_name} from {features_path}')
            features = pd.read_pickle(features_path)

            extracted_features.append(features)

    params['features'] = df_feature_params.to_dict('records')
    extract_features_df = pd.concat(extracted_features)
    check_columns({'feature_name','feature_values','feature_modality'}, extract_features_df.columns)
    check_duplicates(
        ['participant_id', 'trigger', 'chunk_index', 'feature_modality', 'feature_name'],
        extract_features_df,
    )
    return extract_features_df
