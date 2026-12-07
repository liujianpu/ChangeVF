import json
from types import SimpleNamespace


def load_args_from_json(path):
    with open(path) as file:
        return SimpleNamespace(**json.load(file))
