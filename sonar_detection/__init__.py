def __getattr__(name):
    if name == "FishDetector":
        from .detector import FishDetector

        return FishDetector
    raise AttributeError(name)
