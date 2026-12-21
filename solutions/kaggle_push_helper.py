import json
import shutil
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

workspace = Path("C:/Users/Hkate'/WorkBuddy/2026-11-30-00-27-09")
push_dir = workspace / ".kaggle_push"
script = (workspace / "name_that_llm_deberta.py").read_text(encoding="utf-8")

nb = {
    "cells": [
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": script.splitlines(keepends=True),
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.13"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

nb_path = push_dir / "ntl_deberta.ipynb"
nb_path.write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")

meta_path = push_dir / "kernel-metadata.json"
meta = json.loads(meta_path.read_text(encoding="utf-8"))
meta.pop("id_no", None)
meta.pop("docker_image", None)
meta["code_file"] = nb_path.name
meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

api = KaggleApi()
api.authenticate()
result = api.kernels_push(str(push_dir))
print("PUSHED", result)
