import json

from pathlib import Path

from src.models import StudentSearchResults

from pydantic import BaseModel


def save_model(model: BaseModel, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    model.model_dump_json(indent=2)

def load_model(path: Path, StudentSearchResults: )