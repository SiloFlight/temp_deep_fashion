from torch.utils.data import Dataset
from torch.nn import Identity
from torchvision.io import decode_image,ImageReadMode

from src.schema import ImageRecord,ImageExample
from src.constants import DEEP_FASHION_DIR
from src.data.parse import load_image_records
from src.data.filter import filter_by_split,filter_by_category
from src.data.reindex import create_category_map,create_attribute_map
from src.data.labels import create_attribute_label,create_category_label
from src.models.res_net import train_transforms,eval_transforms

class DFDataset(Dataset):
    def __init__(self, *, records : list[ImageRecord], 
                category_map : dict[int,int],
                attribute_map : dict[int,int],
                transforms):
        
        self.category_map = category_map
        self.attribute_map = attribute_map
        self.valid_categories = list(category_map.keys())
        self.valid_attributes = list(attribute_map.keys())
        
        self.records = filter_by_category(records,self.valid_categories)
        
        self.transforms = Identity() if transforms is None else transforms
    
    def __len__(self):
        return len(self.records)
    
    def __getitem__(self, index) -> ImageExample:
        record = self.records[index]
        
        return ImageExample(
            image=self.transforms(decode_image(str(DEEP_FASHION_DIR / record.path),mode=ImageReadMode.RGB)),
            category=create_category_label(record.category,self.category_map),
            attributes=create_attribute_label(record.attributes,self.attribute_map)
        )

def get_reindex_maps() -> tuple:
    """Returns a tuple containing the records after dropping categories, as well as the reindexing maps for categories and attributes."""
    base_records = load_image_records()
    
    train_records = filter_by_split(base_records,'train')
    
    category_map = create_category_map(train_records)
    
    vaid_categories = list(category_map.keys())
    
    train_records = filter_by_category(train_records,vaid_categories)
    
    attribute_map = create_attribute_map(train_records)
    
    return filter_by_category(base_records,vaid_categories),category_map,attribute_map

def load_records() -> tuple[list[ImageRecord],list[ImageRecord],list[ImageRecord]]:
    valid_records,category_map,attribute_map = get_reindex_maps()
        
    train_records = filter_by_split(valid_records,'train')
    val_records = filter_by_split(valid_records,'val')
    test_records = filter_by_split(valid_records,'test')
    
    return train_records,val_records,test_records
    

def _create_datasets(train_transforms, eval_transforms) -> tuple[DFDataset,DFDataset,DFDataset]:
    valid_records,category_map,attribute_map = get_reindex_maps()

    train_records = filter_by_split(valid_records,'train')
    val_records = filter_by_split(valid_records,'val')
    test_records = filter_by_split(valid_records,'test')

    training_dataset = DFDataset(records = train_records,
                                 category_map=category_map,
                                 attribute_map=attribute_map,
                                 transforms=train_transforms)

    val_dataset = DFDataset(records = val_records,
                            category_map=category_map,
                            attribute_map = attribute_map,
                            transforms=eval_transforms)

    test_dataset = DFDataset(records = test_records,
                            category_map=category_map,
                            attribute_map = attribute_map,
                            transforms=eval_transforms)

    return training_dataset,val_dataset,test_dataset

def load_datasets() -> tuple[DFDataset,DFDataset,DFDataset]:
    """Datasets without transforms: images are returned as decoded uint8 tensors of varying size, for inspection."""
    return _create_datasets(None,None)

def get_res_net_datasets() -> tuple[DFDataset,DFDataset,DFDataset]:
    """Datasets with the ResNet34 transforms: augmentation for train, deterministic for val/test."""
    return _create_datasets(train_transforms(),eval_transforms())