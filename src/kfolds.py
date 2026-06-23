import importlib

from src.utils import save_json, load_json


def split_kfolds(dataset, params):
    '''
        parameters:
        - metadata: pandas dataframe with the metadata of the dataset. It must contain the columns 'participant_id', 'diagnosis' and 'gender'
    '''
    name = params['splitter']['name']
    repeats = params['splitter']['repetitions']
    base_path = params['base_path']

    split_path = base_path / 'splits' / f'{name}_repeat-{repeats}.json'
    split_path.parent.mkdir(exist_ok=True, parents=True)
    if split_path.exists():
        return load_json(split_path)

    module = importlib.import_module(f"src.splitter.{name}")
    splits = [getattr(module, 'create_sets')(params, dataset, seed=s) for s in range(repeats)]
    save_json(splits, split_path)
    return splits
