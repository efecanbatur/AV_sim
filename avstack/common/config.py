import copy
import yaml

class Cfg(dict):

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError("config has no key '%s'" % key)
    def __setattr__(self, key, value):
        self[key] = value

    def __deepcopy__(self, memo):
        return Cfg(copy.deepcopy(dict(self), memo))
def _wrap(obj):
    if isinstance(obj, dict):
        return Cfg({k: _wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap(v) for v in obj]
    return obj
def load_config(path):
    with open(path, "r") as f:
        return _wrap(yaml.safe_load(f))

def from_dict(d):
    return _wrap(copy.deepcopy(d))
