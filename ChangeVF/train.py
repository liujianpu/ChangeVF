#!/usr/bin/env python3
"""Train ChangeVF on VTMOT with seed 2027."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ChangeVF.common import PROJECT_ROOT, arguments, configuration, run_directory, dataset


def save_torch(path, value):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def main():
    args = arguments(__doc__).parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    os.chdir(PROJECT_ROOT)
    train_full(configuration(args), 'cuda:0')


def train_full(cfg, device_name):
    import csv
    import logging
    import random
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader
    from src.dataset import DatasetMode
    from ChangeVF.scheduler import IterExponential
    from ChangeVF.seeding import seed_all
    from ChangeVF.model import ChangeVF
    from ChangeVF.loss import FusionLoss

    run = run_directory(cfg)
    run.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, run / 'config.yaml')
    (run / 'seed.txt').write_text(f'{cfg.seed}\n')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(run / 'train.log')], force=True)
    seed_all(cfg.seed)
    model = ChangeVF(**cfg.model).to(device_name)
    criterion = FusionLoss(**cfg.loss).to(device_name)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.train.learning_rate)
    schedule = IterExponential(cfg.train.iterations, cfg.train.final_lr_ratio, cfg.train.warmup_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    accumulation = cfg.train.effective_batch_size // cfg.train.batch_size
    iteration, epoch, next_batch = 0, 1, 0
    pending_rng = None
    latest = run / 'checkpoint/latest.pt'
    if latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=False)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        iteration, epoch, next_batch = state['iteration'], state['epoch'], state['next_batch']
        pending_rng = state['rng']

    def checkpoint():
        save_torch(latest, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                   scheduler=scheduler.state_dict(), iteration=iteration, epoch=epoch, next_batch=next_batch,
                   rng=dict(python=random.getstate(), numpy=np.random.get_state(),
                            torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())))

    csv_path = run / 'training.csv'
    fields = ['iteration', 'epoch', 'learning_rate', *criterion.output_names]
    retained = []
    if csv_path.exists():
        with csv_path.open(newline='') as file:
            retained = [row for row in csv.DictReader(file) if int(row['iteration']) <= iteration]
    with csv_path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(retained)
    logging.info('seed=%d iterations=%d effective_batch=%d resume_iter=%d',
                 cfg.seed, cfg.train.iterations, cfg.train.effective_batch_size, iteration)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    micro_step = 0
    totals = torch.zeros(len(criterion.output_names), device=device_name, dtype=torch.float64)
    with csv_path.open('a', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        while iteration < cfg.train.iterations:
            epoch_seed = cfg.seed + epoch - 1
            seed_all(epoch_seed)
            data = dataset(cfg, 'VTMOT', DatasetMode.TRAIN, epoch)
            loader = DataLoader(data, batch_size=cfg.train.batch_size, shuffle=True,
                                generator=torch.Generator().manual_seed(epoch_seed),
                                num_workers=cfg.train.num_workers, drop_last=True)
            batches = iter(loader)
            for _ in range(next_batch):
                next(batches)
            if pending_rng is not None:
                random.setstate(pending_rng['python'])
                np.random.set_state(pending_rng['numpy'])
                torch.set_rng_state(pending_rng['torch'])
                torch.cuda.set_rng_state_all(pending_rng['cuda'])
                pending_rng = None
            for batch_index, batch in enumerate(batches, start=next_batch):
                ir, vis = batch['ir'].to(device_name), batch['rgb'].to(device_name)
                losses = criterion(model(ir, vis), ir, vis)
                (losses['loss'] / accumulation).backward()
                micro_step += 1
                next_batch = batch_index + 1
                totals.add_(torch.stack([losses[key].detach() for key in criterion.output_names]).double(),
                            alpha=1 / accumulation)
                if micro_step < accumulation:
                    continue
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                iteration += 1
                micro_step = 0
                if iteration % cfg.train.log_every == 0 or iteration == cfg.train.iterations:
                    values = dict(zip(criterion.output_names, totals.cpu().tolist()))
                    writer.writerow(dict(iteration=iteration, epoch=epoch,
                                         learning_rate=scheduler.get_last_lr()[0], **values))
                    file.flush()
                    logging.info('iter %d/%d loss=%.5f', iteration, cfg.train.iterations, values['loss'])
                totals.zero_()
                if iteration % cfg.train.backup_every == 0 or iteration == cfg.train.iterations:
                    save_torch(run / f'checkpoint/iter_{iteration:06d}/model.pth', model.state_dict())
                if iteration % cfg.train.save_every == 0 or iteration == cfg.train.iterations:
                    checkpoint()
                if iteration == cfg.train.iterations:
                    break
            epoch += 1
            next_batch = 0


if __name__ == '__main__':
    main()
