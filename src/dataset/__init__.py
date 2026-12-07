"""Infrared-visible datasets used by ChangeVF."""
import os
from omegaconf import OmegaConf
from .base_two_modal_dataset import DatasetMode
from .base_RGBIR_dataset import BaseRGBIRDataset

def get_multi_frame_dataset(cfg, base_data_dir, mode, **kwargs):
    dataset = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    dataset.pop("class_name")
    path = os.path.join(base_data_dir, dataset.pop("dir"))
    return BaseRGBIRDataset(mode=mode, dataset_dir=path, **dataset, **kwargs)
