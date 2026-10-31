import os
import json
import pickle as pkl


def load_metadata(dataset_name, base_dir="./data"):
    with open(os.path.join(base_dir, dataset_name, 'metadata.json'), 'r', encoding='utf-8') as f:
        return json.load(f)


def load_entity_level_dataset(dataset_name, t, n, base_dir="./data"):
    with open(os.path.join(base_dir, dataset_name, '{}{}.pkl'.format(t, n)), 'rb') as f:
        data = pkl.load(f)
    return data
