#!/usr/bin/env python3
"""Train ChangeVF and evaluate its fused frames."""
from pathlib import Path
import argparse
import os
import shlex
import subprocess
import sys

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parent

# Default options. Each can also be set on the command line.
DATA_ROOT = ROOT / 'data'
OUTPUT_ROOT = ROOT / 'output'
PRETRAINED = ROOT / 'weight/changevf.pth'
DATASETS = ['HDO', 'VTMOT']
GPU = 0
SEED = 2027
TRAIN_ITERATIONS = 20000
BATCH_SIZE = 4
EFFECTIVE_BATCH_SIZE = 32
NUM_WORKERS = 8
CPU_THREADS = 8


def main(default_stages=None, default_datasets=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stages', nargs='+', choices=('train', 'infer', 'metrics'),
                        default=default_stages or ['train', 'infer', 'metrics'])
    parser.add_argument('--datasets', nargs='+', choices=('VTMOT', 'HDO', 'M3SVD', 'NOT-156'), default=default_datasets or DATASETS)
    parser.add_argument('--dataset', choices=('VTMOT', 'HDO', 'M3SVD', 'NOT-156'))
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--output-root', type=Path, default=OUTPUT_ROOT)
    parser.add_argument('--config', type=Path, default=ROOT/'config/changevf.yaml')
    parser.add_argument('--weights', type=Path, help='Checkpoint for inference; defaults to released weights')
    parser.add_argument('--run-name', default='ChangeVF')
    parser.add_argument('--gpu', type=int, default=GPU)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--iterations', type=int, default=TRAIN_ITERATIONS)
    parser.add_argument('--eval-iteration', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    parser.add_argument('--effective-batch-size', type=int, default=EFFECTIVE_BATCH_SIZE)
    parser.add_argument('--num-workers', type=int, default=NUM_WORKERS)
    parser.add_argument('--cpu-threads', type=int, default=CPU_THREADS)
    parser.add_argument('--metrics', nargs='+', choices=('Metric_MS2R', 'Metric_feaCD', 'Metric_MI', 'Metric_MS_SSIM', 'Metric_SCD', 'Metric_VIF'), help='Select paper metrics')
    args = parser.parse_args()
    datasets = [args.dataset] if args.dataset else args.datasets
    iteration = args.eval_iteration if args.eval_iteration is not None else args.iterations
    cfg = OmegaConf.load(args.config)
    cfg.run_name, cfg.seed = args.run_name, args.seed
    cfg.train.iterations, cfg.train.batch_size = args.iterations, args.batch_size
    cfg.train.effective_batch_size, cfg.train.num_workers = args.effective_batch_size, args.num_workers
    cfg.test.num_workers = args.num_workers
    if args.metrics:
        cfg.test.metrics = args.metrics
    output = args.output_root.resolve()
    cfg.paths.data_root = str(args.data_root.resolve())
    cfg.paths.runs_root = str(output/'runs')
    cfg.paths.frames_root = str(output/'frames')
    cfg.paths.metrics_root = str(output/'metrics')
    config_dir = output/'configs'/cfg.run_name
    config_dir.mkdir(parents=True, exist_ok=True)
    train_config = config_dir/'train.yaml'
    OmegaConf.save(cfg, train_config)
    env = dict(os.environ, OMP_NUM_THREADS=str(args.cpu_threads), MKL_NUM_THREADS=str(args.cpu_threads),
               OPENBLAS_NUM_THREADS=str(args.cpu_threads), PYTHONUNBUFFERED='1')

    def stage(name, path):
        command = [sys.executable, str(ROOT/'ChangeVF'/f'{name}.py'), '--config', str(path), '--gpu', str(args.gpu)]
        print(shlex.join(command), flush=True)
        subprocess.run(command, cwd=ROOT, env=env, check=True)

    if 'train' in args.stages:
        stage('train', train_config)
    for dataset in datasets:
        evaluation = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        evaluation.test.dataset, evaluation.test.iteration = dataset, iteration
        if 'train' not in args.stages:
            evaluation.test.weights = str((args.weights or PRETRAINED).resolve())
        path = config_dir/f'eval_{dataset}_iter{iteration:06d}.yaml'
        OmegaConf.save(evaluation, path)
        for name in ('infer', 'metrics'):
            if name in args.stages:
                stage(name, path)


if __name__ == '__main__':
    main()
