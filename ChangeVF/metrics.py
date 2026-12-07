#!/usr/bin/env python3
"""Evaluate the six paper metrics and save their averages as CSV."""
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ChangeVF.common import PROJECT_ROOT, arguments, configuration, dataset, export_directory


def main():
    parser = arguments(__doc__, evaluation=True)
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    os.chdir(PROJECT_ROOT)
    calculate_metrics(configuration(args))


def calculate_metrics(cfg):
    import numpy as np
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from src.dataset import DatasetMode
    import metrics
    from ChangeVF.infer import frame_path

    torch.hub.set_dir(str(PROJECT_ROOT / 'checkpoint/torchvision'))
    functions = {
        'Metric_MS2R': metrics.Metric_MS2R,
        'Metric_feaCD': metrics.Metric_feaCD,
        'Metric_MI': metrics.Metric_MI,
        'Metric_MS_SSIM': metrics.Metric_MS_SSIM,
        'Metric_SCD': metrics.Metric_SCD,
        'Metric_VIF': metrics.Metric_VIF,
    }
    names = list(cfg.test.metrics)
    totals = {name: 0.0 for name in names}
    data = dataset(cfg, cfg.test.dataset, DatasetMode.TEST)
    loader = DataLoader(data, batch_size=1, shuffle=False, num_workers=cfg.test.num_workers)
    frames_dir = export_directory(cfg)
    with torch.no_grad():
        for batch in tqdm(loader, desc=f'Metrics {cfg.test.dataset}'):
            paths = batch['data_path_ls_dict']['ir']
            frames = []
            for i in range(1, 4):
                image = np.asarray(Image.open(frame_path(frames_dir, paths[i][0])).convert('RGB'))
                frames.append(torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255)
            fused = torch.stack(frames).unsqueeze(0).cuda()
            ir, vis = batch['ir'].cuda(), batch['rgb'].cuda()
            for name in names:
                if name in ('Metric_MS2R', 'Metric_feaCD'):
                    inputs = (fused, ir[:, 1:4], vis[:, 1:4])
                else:
                    inputs = (fused[:, 1], ir[:, 2], vis[:, 2])
                totals[name] += functions[name](*(torch.round(x * 255) for x in inputs)).item()
    from ChangeVF.common import evaluation_name
    output = Path(cfg.paths.metrics_root) / evaluation_name(cfg) / cfg.test.dataset
    output.mkdir(parents=True, exist_ok=True)
    result = output / f'eval-{cfg.test.dataset}.csv'
    with result.open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(names)
        writer.writerow([totals[name] / len(data) for name in names])
    print(f'[complete] {result}', flush=True)


if __name__ == '__main__':
    main()
