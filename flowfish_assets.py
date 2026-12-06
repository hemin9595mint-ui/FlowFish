import json
import os
from pathlib import Path


def private_file(relative):
    configured = os.environ.get("FLOWFISH_ASSETS")
    if configured:
        return Path(configured).expanduser().resolve() / relative
    parent = Path(__file__).resolve().parent.parent
    roots = (parent / "Flowfish-private", parent.parent / "Flowfish-private")
    root = next((p for p in roots if p.is_dir()), roots[0])
    return root / relative


def read_private_json(relative):
    path = private_file(relative)
    try:
        with path.open(encoding="utf-8-sig") as stream:
            settings = json.load(stream)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"缺少本地配置 {path}。请按 README 准备资源并设置 FLOWFISH_ASSETS。"
        ) from None
    if not isinstance(settings, dict):
        raise ValueError(f"配置文件须包含 JSON 对象 {path}")
    return settings
