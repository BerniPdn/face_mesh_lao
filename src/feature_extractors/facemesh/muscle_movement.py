from typing import List, Union, Optional
import pickle
import numpy as np
import json
from src.utils import logger

valid_facemesh_features = ['connectivity', 'psd', 'hoi']

def normalize(obj):
    if isinstance(obj, dict):
        return {k: normalize(obj[k]) for k in sorted(obj)}
    elif isinstance(obj, list):
        normalized = [normalize(e) for e in obj]
        try:
            # Sort lists of scalars or dicts via their stringified form
            return sorted(normalized, key=lambda x: json.dumps(x, sort_keys=True))
        except TypeError:
            return normalized  # Fallback: leave list order as-is
    else:
        return obj

def get_hash(hoi_params, length=4):
    import hashlib
    normalized = normalize(hoi_params)
    json_str = json.dumps(normalized, sort_keys=True, separators=(',', ':'))  # Compact representation
    return hashlib.md5(json_str.encode()).hexdigest()[:length]

def extract_facemesh_features(X: np.ndarray, hoi_params: dict, epoch_size: Union[int,None], fps: int = 30, feature_set: Optional[List[str]] = None):
    from src.feature_extractors.facemesh.Epoching import Epoching
    from src.feature_extractors.facemesh.ConnectivityMarkers import ConnectivityMarkers
    from src.feature_extractors.facemesh.SpectralMarkers import PowerExpectralDensity
    from src.feature_extractors.facemesh.HOI import HOI
    
    # X = |n_frames| x |n_components|
    assert X.ndim == 2, f'Input data must be 2D. Got {X.ndim}D data instead.'

    feature_set = feature_set or ['connectivity', 'psd', 'hoi']
    if any([x not in ['connectivity', 'psd', 'hoi'] for x in feature_set]):
        message = 'Invalid feature set. Please select at least one of: connectivity, psd, hoi'
        logger.error(message)
        raise ValueError(message)

    logger.info('Extracting facemesh features')

    # Facemesh = |n_components| x |n_frames|
    X = X.transpose(1, 0)

    # Divide the 5 seconds overlaped sliding window epochs
    # X = |n_epochs| x |n_components| x |epoch_size|
    if epoch_size is not None:
        logger.info(f'Epoching signal with epoch size: {epoch_size}')
        X_epochs = Epoching(X, fps, epoch_size, 1)
    else:
        logger.info('No epoching')
        # No epoching is equivalent to a single epoch with the whole signal
        # X = |n_epochs = 1| x |n_components| x |epoch_size = n_frames|
        X_epochs = np.array([X])


    # Connectivity
    corr_res = {}
    if 'connectivity' in feature_set:
        logger.info('Calculating Connectivity features')
        connectivity = ConnectivityMarkers()
        corr_res = connectivity.get_connectivity_features(X_epochs)
        corr_res = {'connectivity__' + k: v for k, v in corr_res.items()}

    # Power spectral density
    psd_res = {}
    if 'psd' in feature_set:
        logger.info('Calculating power spectral density')
        psd = PowerExpectralDensity()
        psd_res = psd.get_psd(X_epochs, fps)
        psd_res = {'psd__' + k: v for k, v in psd_res.items()}

    # Higher Order Interactions
    hoi_res = {}
    if 'hoi' in feature_set:
        logger.info('Calculating HOI features')
        hoi = HOI()
        hoi_res = hoi.get_hoi_measures(X, **hoi_params)
        hoi_res = {'hoi__' + k: v for k, v in hoi_res.items()}
    
    return {
        **corr_res,
        **psd_res,
        **hoi_res
    }

def extract_distances_from_facemesh(facemesh: np.ndarray):
    import mediapipe as mp
    
    landmark_connections = np.array([
        [l1,l2]
        for (l1,l2) in mp.solutions.face_mesh.FACEMESH_TESSELATION
    ])


    logger.info('Extracting distances from facemesh')
    """
    Returns an array of shape (n_frames, n_edges) with the
    Euclidean distances for each edge in each frame.
    """
    # Convert edges to an (n_edges, 2) NumPy array
    l1 = landmark_connections[:, 0]         # shape: (n_edges,)
    l2 = landmark_connections[:, 1]         # shape: (n_edges,)

    # facemesh is shape (n_frames, num_landmarks, 3)
    # We want distances for each frame and each edge:
    #   - For each frame, pick the 3D points for l1 and l2
    #   - Subtract, then compute Euclidean norm

    # Gather the point coordinates for each edge index, across all frames
    #   shape after indexing: (n_frames, n_edges, 3)
    coords_l1 = facemesh[:, l1, :]
    coords_l2 = facemesh[:, l2, :]

    # Compute differences -> shape (n_frames, n_edges, 3)
    diffs = coords_l1 - coords_l2

    # Euclidean norm along the last axis (the 3D axis)
    #   -> shape (n_frames, n_edges)
    distances = np.linalg.norm(diffs, axis=2)

    return distances

def get__muscle_movement__filename(params):
    n_components = params.get('n_components', 'full')
    n_components = int(n_components) if n_components != 'full' else n_components
    epoch_size = int(params.get('epoch_size')) if params.get('epoch_size') is not None else 'None'
    set_name = '+'.join(params.get('feature_set', valid_facemesh_features))
    
    name = f'musclemovement_components-{n_components}_epoch-{epoch_size}_set-{set_name}'
    
    if 'hoi' in set_name:
        hoi_params = params.get('hoi_params', {})
        hoi_params_hash = get_hash(hoi_params)
        name += f'_hoi-{hoi_params_hash}'

    return name + '_features'

def get__muscle_movement__features(df_dataset, hoi_params, epoch_size, n_components=None, feature_set=None, **kwargs):
    from sklearn.decomposition import PCA
    
    # Convert to int if it is a float
    epoch_size = int(epoch_size) if epoch_size is not None else None
    n_components = int(n_components) if n_components is not None else None
    feature_set = feature_set or valid_facemesh_features # Default feature set

    logger.info('Extracting muscle movement features')

    for i, row in df_dataset.iterrows():
        facemesh_path = row['facemesh_path']
        chunk_index = row['chunk_index']
        participant_id = row['participant_id']
        trigger = row['trigger']
        logger.info(f'Processing facemesh: {facemesh_path}, chunk {chunk_index}')
        logger.info(f'Facemesh correspond to: Participant_id = {participant_id}, Trigger ={trigger}, Chunk_index = {chunk_index}')

        # Load facemesh data
        facemesh = pickle.load(open(facemesh_path, 'rb'))
        assert sum(1 for x in facemesh if x['chunk_index'] == chunk_index) == 1, f'Incorrect number of facemesh data for chunk {chunk_index}'
        facemesh = next(x for x in facemesh if x['chunk_index'] == chunk_index)['landmarks']

        # |n_frames| x |landmark_connections|
        distances = extract_distances_from_facemesh(facemesh)
        
        if (n_components is not None) and (n_components < distances.shape[1]):
            n_components = int(n_components) # convert to int if it is a float
            logger.info(f'Reducing dimensionality of distances from {distances.shape[1]} to {n_components}')
            pca = PCA(n_components=n_components)
            # |n_frames| x |n_components|
            distances = pca.fit_transform(distances)
        
        facemesh_features = extract_facemesh_features(distances, hoi_params, epoch_size, feature_set=feature_set)
        
        # Sort and store features
        facemesh_features = [(k,v) for k,v in facemesh_features.items()]
        facemesh_features.sort(key=lambda x: x[0])  # Sort features by key
        facemesh_features_values = [v for k,v in facemesh_features]
        facemesh_features_names = [k for k,v in facemesh_features]
        
        df_dataset.at[i, 'feature_values'] = facemesh_features_values
        df_dataset.at[i, 'feature_names'] = facemesh_features_names
        
        logger.info(f'Number of extracted features: {len(facemesh_features)}')
    
    return df_dataset