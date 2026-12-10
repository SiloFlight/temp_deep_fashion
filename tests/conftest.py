"""A small synthetic dataset in DeepFashion's file format, so the tests run anywhere without the real images."""
import shutil
from pathlib import Path

import pytest
import torch
from torchvision.io import write_jpeg

from src.data.prepare import PreparedData,prepare_dataset

CATEGORIES = ("Blouse", "Dress", "Tee")
ATTRIBUTES = ("floral print", "lace", "denim", "maxi", "stripe", "knit", "sheer", "pleated", "crop", "v-neck", "boxy", "fringe")
IMAGES_PER_CATEGORY = 50
FOLDERS_PER_CATEGORY = 5

def _write_dataset(root : Path) -> None:
    generator = torch.Generator().manual_seed(0)
    category_lines,attribute_lines = [],[]

    for c,category in enumerate(CATEGORIES):
        for i in range(IMAGES_PER_CATEGORY):
            path = f"img/{category}_Style_{i % FOLDERS_PER_CATEGORY}/img_{i:08d}.jpg"
            (root / path).parent.mkdir(parents=True, exist_ok=True)

            #Portrait or landscape, so padding to a square is exercised
            height,width = (60, 40) if i % 2 else (40, 60)
            write_jpeg(torch.randint(0, 256, (3, height, width), dtype=torch.uint8, generator=generator), str(root / path))

            #Attribute j present with probability ~0.3, plus one attribute tied to the category
            present = (torch.rand(len(ATTRIBUTES), generator=generator) < 0.3)
            present[c] = True

            category_lines.append(f"{path} {c + 1}")
            attribute_lines.append(f"{path} " + " ".join("1" if p else "-1" for p in present))

    for folder in ("Blouse_Style_9", "Tee_Style_9"):
        (root / "img" / folder).mkdir()

    #A plain repeat: a byte-identical copy with the same labels
    shutil.copy(root / "img/Blouse_Style_0/img_00000000.jpg", root / "img/Blouse_Style_9/img_00000000.jpg")
    category_lines.append(f"img/Blouse_Style_9/img_00000000.jpg {category_lines[0].split()[1]}")
    attribute_lines.append("img/Blouse_Style_9/img_00000000.jpg " + attribute_lines[0].split(maxsplit=1)[1])

    #A conflict: a byte-identical copy labelled with a different category
    shutil.copy(root / "img/Dress_Style_1/img_00000001.jpg", root / "img/Tee_Style_9/img_00000001.jpg")
    category_lines.append("img/Tee_Style_9/img_00000001.jpg 3")
    attribute_lines.append("img/Tee_Style_9/img_00000001.jpg " + " ".join(["-1"] * len(ATTRIBUTES)))

    (root / "list_category_cloth.txt").write_text(f"{len(CATEGORIES)}\ncategory_name  category_type\n" + "".join(f"{c} 1\n" for c in CATEGORIES))
    (root / "list_attr_cloth.txt").write_text(f"{len(ATTRIBUTES)}\nattribute_name  attribute_type\n" + "".join(f"{a} 1\n" for a in ATTRIBUTES))
    (root / "list_category_img.txt").write_text(f"{len(category_lines)}\nimage_name  category_label\n" + "\n".join(category_lines) + "\n")
    (root / "list_attr_img.txt").write_text(f"{len(attribute_lines)}\nimage_name  attribute_labels\n" + "\n".join(attribute_lines) + "\n")

@pytest.fixture(scope="session")
def synthetic_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("data") / "DeepFashion"
    root.mkdir()
    _write_dataset(root)
    return root

@pytest.fixture(scope="session")
def prepared(synthetic_root : Path) -> PreparedData:
    #Each category needs ceil(5 / 0.15) = 34 images to be kept; every synthetic category has 50
    return prepare_dataset(root=synthetic_root, hashes_path=synthetic_root.parent / "hashes.json", split_file=synthetic_root.parent / "split.json.gz",
                           min_val_per_category=5, train_limit=None, eval_limit=None)
