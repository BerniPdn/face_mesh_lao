import argparse
import hashlib
import json
import logging
from pathlib import PosixPath
import numpy as np

import yaml


def create_hash(config: dict) -> str:
    # Convert config dict to a JSON string (sorted to ensure consistency)
    config_json = json.dumps(config, sort_keys=True)

    # Create a SHA-256 hash object
    hash_object = hashlib.sha256()

    # Update the hash object with the combined input (must be encoded to bytes)
    hash_object.update(config_json.encode('utf-8'))

    # Return the hexadecimal representation of the hash
    return hash_object.hexdigest()


# Create a custom logger
logger = logging.getLogger(__name__)


def config_logger(logfile: str, level: int = logging.DEBUG):
    
    # If logfile exists, delete it
    if PosixPath(logfile).exists():
        PosixPath(logfile).unlink()
    
    # Create handlers: one for the console and one for the file
    console_handler = logging.StreamHandler()
    file_handler = logging.FileHandler(logfile)

    # Set the minimum logging level (DEBUG, INFO, WARNING, etc.)
    logger.setLevel(level)

    # Set the logging level for each handler (optional)
    console_handler.setLevel(level)
    file_handler.setLevel(level)

    # Create a logging format
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

    # Set the formatter for the handlers
    console_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)

    # Add the handlers to the logger
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


def cache_option():
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--cache', dest='cache', action='store_true')
    return parser.parse_args().cache


def user_input():
    parser = argparse.ArgumentParser()
    parser.add_argument('-u', '--username', dest='username', required=True)
    parser.add_argument('-p', '--password', dest='password', required=True)
    args = parser.parse_args()
    return args.username, args.password


def save_config(params):
    params_to_save = params.copy()
    
    # remove sencitive data
    for param in ['participants','password','username']:
        if param in params_to_save:
            del params_to_save[param]
    
    with open(str(params['experiment_path'] / 'config.yaml'), 'w') as file:
        for k, v in params_to_save.items():
            if type(v) is PosixPath:
                params_to_save[k] = str(v)
        yaml.dump(params_to_save, file)


def save_json(data, filename):
    with open(filename, 'w') as file:
        json.dump(data, file)


def load_json(filename):
    with open(filename, 'r') as file:
        return json.load(file)


def check_columns(mandatory_columns, df_columns):
    if len(mandatory_columns - set(df_columns)) != 0:
        raise Exception(f'Missing mandatory columns: {mandatory_columns - set(df_columns)}')


def check_modality(features_params, columns):
    for modality in features_params['modality'].unique():
        assert f'{modality}_path' in columns

def check_columns_type(columns, df):
    # Columns is a dict of column name as key and type as value
    
    for column, dtype in columns.items():
        assert df[column].dtype == dtype, f'Column {column} is not of type {dtype}'

def check_duplicates(key_cols, df):
    # Check for duplicated keys in trimmed_dataset
    duplicates = df.duplicated(subset=key_cols, keep=False)
    if duplicates.any():
        raise ValueError(f'Dataframe has non-unique keys for ({", ".join(key_cols)}).')

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if callable(obj):
            return obj.__name__
        return super(NpEncoder, self).default(obj)