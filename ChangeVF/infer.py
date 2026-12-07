#!/usr/bin/env python3
"""Fuse three frame pairs and save the center frame."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ChangeVF.common import PROJECT_ROOT, arguments, configuration, checkpoint_path, dataset, export_directory


def frame_path(directory, source_path):
    path = Path(source_path)
    return directory / path.parts[0] / (path.stem + '.png')


def main():
    args = arguments(__doc__, evaluation=True).parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    os.chdir(PROJECT_ROOT)
    export_frames(configuration(args))


def export_frames(cfg, device_name='cuda:0'):
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from src.dataset import DatasetMode
    from ChangeVF.model import ChangeVF

    model = ChangeVF(**cfg.model).to(device_name).eval()
    model.load_state_dict(torch.load(checkpoint_path(cfg), map_location=device_name, weights_only=True))
    data = dataset(cfg, cfg.test.dataset, DatasetMode.TEST, num_frames=3)
    loader = DataLoader(data, batch_size=1, num_workers=cfg.test.num_workers)
    directory = export_directory(cfg)
    with torch.no_grad():
        for batch in tqdm(loader, desc=f'Infer {cfg.test.dataset}'):
            fused = model(batch['ir'].to(device_name), batch['rgb'].to(device_name))[0, 0]
            output = frame_path(directory, batch['data_path_ls_dict']['ir'][1][0])
            output.parent.mkdir(parents=True, exist_ok=True)
            image = (fused.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
            Image.fromarray(image).save(output)
    print(f'[complete] {directory}', flush=True)


if __name__ == '__main__':
    main()
