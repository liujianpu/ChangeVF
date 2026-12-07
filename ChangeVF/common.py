"""Paths, configuration and dataset loading for ChangeVF."""
import argparse
from pathlib import Path

from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / 'config/changevf.yaml'
DATASET_CONFIGS = {
    'VTMOT': 'config/dataset/IVF/VTMOT/vtmot_5-frame.yaml',
    'HDO': 'config/dataset/IVF/HDO/HDO_5-frame.yaml',
    'M3SVD': 'config/dataset/IVF/M3SVD/M3SVD_5-frame.yaml',
    'NOT-156': 'config/dataset/IVF/NOT-156/NOT-156_5-frame.yaml',
}


def arguments(description, evaluation=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--run-name')
    parser.add_argument('--seed',type=int)
    if evaluation:
        parser.add_argument('--dataset',choices=tuple(DATASET_CONFIGS))
        parser.add_argument('--iteration',type=int,help='Evaluate this saved checkpoint')
    return parser


def configuration(args):
    cfg = OmegaConf.load(args.config)
    if args.run_name is not None:
        cfg.run_name = args.run_name
    if args.seed is not None:
        cfg.seed = args.seed
    if hasattr(args,'dataset') and args.dataset is not None:
        cfg.test.dataset = args.dataset
    if hasattr(args,'iteration') and args.iteration is not None:
        cfg.test.iteration = args.iteration
    return cfg


def run_directory(cfg):
    return Path(cfg.paths.runs_root)/cfg.run_name


def checkpoint_path(cfg):
    if cfg.test.get('weights'):
        return Path(cfg.test.weights)
    iteration = cfg.test.get('iteration',cfg.train.iterations)
    return run_directory(cfg)/f'checkpoint/iter_{iteration:06d}/model.pth'


def evaluation_name(cfg):
    if 'iteration' in cfg.test:
        return f'{cfg.run_name}__iter{cfg.test.iteration:06d}'
    return cfg.run_name


def dataset(cfg, name, mode, epoch=1, *, num_frames=None):
    from src.dataset import DatasetMode,get_multi_frame_dataset
    data_cfg = OmegaConf.load(PROJECT_ROOT/DATASET_CONFIGS[name])
    if num_frames is not None:
        data_cfg.num_frames = num_frames
    kwargs = {}
    if mode == DatasetMode.TRAIN:
        kwargs = dict(augmentation_args=OmegaConf.create(dict(lr_flip_p=cfg.train.lr_flip_p,
                       random_crop_hw=list(cfg.train.crop_hw))),init_seed=cfg.seed+epoch-1)
    return get_multi_frame_dataset(data_cfg,str(cfg.paths.data_root),mode,**kwargs)


def export_directory(cfg):
    return Path(cfg.paths.frames_root)/evaluation_name(cfg)/cfg.test.dataset

