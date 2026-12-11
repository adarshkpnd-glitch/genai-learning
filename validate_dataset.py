
import json

from pathlib import Path

from app.schemas.research import ResearchBrief


dataset_path = Path("data/evaluations/research_briefs.json")

with open(dataset_path, "r", encoding="utf-8") as file:
    raw_data = json.load(file)


briefs = [
    ResearchBrief.model_validate(item)
    for item in raw_data
]

dev_data = [
    item for item in briefs
    if item.split == "dev"
]

test_data = [
    item for item in briefs
    if item.split == "test"
]

ids = [item.id for item in briefs]

assert len(ids) == len(set(ids)), "Duplicate IDs found!"

assert len(briefs) == 24, "Expected 24 briefs"

assert len(dev_data) == 12, "Expected 12 dev briefs"

assert len(test_data) == 12, "Expected 12 test briefs"


print("Dataset validation successful!")
print("Total briefs:", len(briefs))
print("Development briefs:", len(dev_data))
print("Testing briefs:", len(test_data))
