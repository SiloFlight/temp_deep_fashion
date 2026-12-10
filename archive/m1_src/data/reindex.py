from src.schema import ImageRecord
from src.data.parse import load_image_records
from src.data.filter import filter_by_split
from src.constants import MIN_CATEGORY_RATE,MIN_ATTRIBUTE_RATE,NUM_CATEGORIES,NUM_ATTRIBUTES

def _compute_category_count(records : list[ImageRecord]) -> list[int]:
    L = [0] * NUM_CATEGORIES
    
    for record in records:
        L[record.category] += 1
    
    return L

def _compute_attribute_count(records : list[ImageRecord]) -> list[int]:
    L = [0] * NUM_ATTRIBUTES
    
    for record in records:
        for attribute_index in record.attributes:
            L[attribute_index] += 1
    
    return L

def create_category_map(records : list[ImageRecord] | None = None) -> dict[int,int]:
    """Dictionary mapping old category indices to category indices after category removal."""
    if records is None:
        records = filter_by_split(load_image_records(),'train')
    
    min_occ = int(len(records) * MIN_CATEGORY_RATE)
    
    category_counts = _compute_category_count(records)
    
    valid_indices = [i for i in range(len(category_counts)) if category_counts[i] >= min_occ]
    
    return { valid_indices[i]:i for i in range(len(valid_indices))}
        
    

def create_attribute_map(records : list[ImageRecord] | None = None) -> dict[int,int]:
    """Dictionary mapping old attribute indices to attribute indices after attribute_removal"""
    if records is None:
        records = filter_by_split(load_image_records(),'train')
        
    min_occ = int(len(records) * MIN_ATTRIBUTE_RATE)
    
    attribute_counts = _compute_attribute_count(records)
    
    valid_indices = [i for i in range(len(attribute_counts)) if attribute_counts[i] >= min_occ]
    
    return {valid_indices[i]:i for i in range(len(valid_indices))} 