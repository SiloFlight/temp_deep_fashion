from src.schema import ImageRecord,Split

def filter_by_split(records : list[ImageRecord], split : Split) -> list[ImageRecord]:
    return [record for record in records if record.split == split]

def filter_by_category(records : list[ImageRecord], valid_categories : list[int]) -> list[ImageRecord]:
    return [record for record in records if record.category in valid_categories]