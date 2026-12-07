#!/usr/bin/env python3
"""Reproduce the eight ChangeVF examples in Figure 5."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image, ImageDraw

from ChangeVF.model import ChangeVF

ROOT = Path(__file__).resolve().parent


def load_clip(directory, paths, device):
    frames = [np.array(Image.open(directory / path).convert('RGB')) for path in paths]
    return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float().unsqueeze(0).to(device) / 255


def comparison(rows, labels, path):
    width, height = rows[0][0].size
    sheet = Image.new('RGB', (4 * width, len(rows) * (height + 28)), 'white')
    draw = ImageDraw.Draw(sheet)
    for row, (images, label) in enumerate(zip(rows, labels)):
        for column, (image, title) in enumerate(zip(images, ['Infrared', 'Visible', 'ChangeVF', 'Paper reference'])):
            x, y = column * width, row * (height + 28)
            draw.text((x + 8, y + 7), f'{label} | {title}', fill='black')
            sheet.paste(image, (x, y + 28))
    sheet.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--weights', type=Path, default=ROOT / 'weight/changevf.pth')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/demo')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'output/demo')
    args = parser.parse_args()
    device = f'cuda:{args.gpu}'
    cfg = OmegaConf.load(ROOT / 'config/changevf.yaml')
    model = ChangeVF(**cfg.model).to(device).eval()
    model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    cases = json.loads((args.data_root / 'manifest.json').read_text())['cases']
    results = []
    with torch.no_grad():
        for case in cases:
            ir = load_clip(args.data_root, case['ir'], device)
            vis = load_clip(args.data_root, case['visible'], device)
            output = args.output_root / case['dataset'] / case['scene']
            output.mkdir(parents=True, exist_ok=True)
            rows, labels = [], []
            for target in case['targets']:
                index = target['index']
                fused = model(ir[:, index-1:index+2], vis[:, index-1:index+2])[0, 0]
                array = (fused.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
                image = Image.fromarray(array)
                name = Path(case['ir'][index]).stem
                image.save(output / f'{name}.png')
                reference = Image.open(args.data_root / target['reference']).convert('RGB')
                difference = np.abs(array.astype(np.int16) - np.asarray(reference).astype(np.int16))
                results.append(dict(dataset=case['dataset'], scene=case['scene'], frame=target['label'],
                                    mae_0_255=float(difference.mean()), max_error_0_255=int(difference.max()),
                                    different_pixels=int(np.any(difference, axis=2).sum())))
                rows.append([Image.open(args.data_root / case['ir'][index]).convert('RGB'),
                             Image.open(args.data_root / case['visible'][index]).convert('RGB'), image, reference])
                labels.append(target['label'])
                print(f"{case['dataset']}/{case['scene']}/{name}: "
                      f"MAE={difference.mean():.6f}, max error={difference.max()}", flush=True)
            comparison(rows, labels, output / 'comparison.png')
    report = args.output_root / 'comparison.csv'
    with report.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f'Results: {args.output_root}', flush=True)


if __name__ == '__main__':
    main()
