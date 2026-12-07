# Author: Zixiang Zhao
# Last modified: 2025-10-20

import os
import sys

sys.path.append(os.getcwd())
from src.dataset.base_two_modal_dataset import BaseTwoModalDataset, DatasetMode

rgb_ir_filename_col_names_dict = {
    DatasetMode.TRAIN: ["ir", "rgb"],
    DatasetMode.EVAL: ["ir", "rgb"],
    DatasetMode.TEST: ["ir", "rgb"],
}


class BaseRGBIRDataset(BaseTwoModalDataset):
    def __init__(
        self,
        **kwargs,
    ):
        super().__init__(
            filename_col_names=rgb_ir_filename_col_names_dict,
            **kwargs,
        )

