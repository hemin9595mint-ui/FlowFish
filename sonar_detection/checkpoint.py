import os
import pickle

import torch


class _ModelUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ("models.common", "models.experimental", "models.yolo", "utils.activations"):
            module = f"sonar_detection.{module}"
        if module == "pathlib" and name in ("PosixPath", "WindowsPath"):
            name = "WindowsPath" if os.name == "nt" else "PosixPath"
        return super().find_class(module, name)


class _CheckpointPickle:
    Unpickler = _ModelUnpickler
    load = staticmethod(pickle.load)


def torch_load(path, **kwargs):
    return torch.load(path, pickle_module=_CheckpointPickle, **kwargs)
