#!/usr/bin/env python3
"""The six fusion metrics reported in the paper. Inputs use the range 0--255."""
from functools import lru_cache
import torch
import torch.nn.functional as F


def prepare_inputs(fused, infrared, visible):
    def grayscale(image):
        r, g, b = image.double().unbind(1)
        return torch.round(0.299 * r + 0.587 * g + 0.114 * b)
    return tuple(grayscale(image) for image in (fused, infrared, visible))


def Metric_MI(fused, infrared, visible):
    def mutual_information(first, second):
        values = torch.zeros(first.shape[:2])
        for batch in range(first.shape[0]):
            for channel in range(first.shape[1]):
                counts = torch_contingency_matrix(first[batch, channel].flatten(),
                                                  second[batch, channel].flatten()).double()
                probability = counts / counts.sum()
                log_rows = probability.sum(1).log()[:, None]
                log_columns = probability.sum(0).log()[None, :]
                values[batch, channel] = (probability * (probability.log() - log_rows - log_columns)).nansum()
        return values.mean(1)
    return mutual_information(fused, infrared) + mutual_information(fused, visible)


def get_feaCD_backbone():
    from torchvision.models import resnet18, ResNet18_Weights
    return resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval()


def Metric_VIF(batch, ref1, ref2):
    def vifp_batch(ref, dist):
        ref = ref.to(torch.float64)
        dist = dist.to(torch.float64)
        sigma_nsq = 2.0  # Visual noise variance
        eps = 1e-10
        num = torch.zeros(ref.shape[0], ref.shape[1]).to(dist.device)
        den = torch.zeros(ref.shape[0], ref.shape[1]).to(dist.device)

        for scale in range(1, 5):  # 4 scales
            N = 2**(4 - scale + 1) + 1
            sd = N / 5.0
            win = fspecial_gaussian_torch(N, sd).to(dist.device)

            if scale > 1:
                ref = F.conv2d(ref, win.repeat(batch.shape[1], 1, 1, 1), padding=0, groups=batch.shape[1])[:, :, ::2, ::2]
                dist = F.conv2d(dist, win.repeat(batch.shape[1], 1, 1, 1), padding=0, groups=batch.shape[1])[:, :, ::2, ::2]

            mu1 = F.conv2d(ref, win.repeat(batch.shape[1], 1, 1, 1), padding=0, groups=batch.shape[1])
            mu2 = F.conv2d(dist, win.repeat(batch.shape[1], 1, 1, 1), padding=0, groups=batch.shape[1])
            mu1_sq = mu1 * mu1
            mu2_sq = mu2 * mu2
            mu1_mu2 = mu1 * mu2
            sigma1_sq = F.conv2d(ref * ref, win.repeat(batch.shape[1], 1, 1, 1), padding=0, groups=batch.shape[1]) - mu1_sq
            sigma2_sq = F.conv2d(dist * dist, win.repeat(batch.shape[1], 1, 1, 1), padding=0, groups=batch.shape[1]) - mu2_sq
            sigma12 = F.conv2d(ref * dist, win.repeat(batch.shape[1], 1, 1, 1), padding=0, groups=batch.shape[1]) - mu1_mu2
            sigma1_sq = torch.clamp(sigma1_sq, min=0)
            sigma2_sq = torch.clamp(sigma2_sq, min=0)
            g = sigma12 / (sigma1_sq + eps)
            sv_sq = sigma2_sq - g * sigma12

            g[sigma1_sq < eps] = 0
            sv_sq[sigma1_sq < eps] = sigma2_sq[sigma1_sq < eps]
            sigma1_sq[sigma1_sq < eps] = 0

            g[sigma2_sq < eps] = 0
            sv_sq[sigma2_sq < eps] = 0

            sv_sq[g < 0] = sigma2_sq[g < 0]
            g[g < 0] = 0
            sv_sq[sv_sq <= eps] = eps

            num += torch.sum(torch.log10(1 + g * g * sigma1_sq / (sv_sq + sigma_nsq)), dim=(2,3))
            den += torch.sum(torch.log10(1 + sigma1_sq / sigma_nsq), dim=(2,3))

        vifp_val = num / den
        vifp_val = ignore_nan(vifp_val)
        return vifp_val
    
    with torch.no_grad():
        batch, ref1, ref2 = (image.double() for image in (batch, ref1, ref2))
        vifp1 = torch.mean(vifp_batch(ref1, batch), dim=1)  # (B,)
        vifp2 = torch.mean(vifp_batch(ref2, batch), dim=1)  # (B,)
        return (vifp1 + vifp2) / 2.0

def torch_contingency_matrix(labels_true, labels_pred):
    """PyTorch implementation of contingency matrix, aligned with sklearn"""
    unique_true, map_true = torch.unique(labels_true, return_inverse=True)
    unique_pred, map_pred = torch.unique(labels_pred, return_inverse=True)
    
    contingency = torch.zeros(
        (len(unique_true), len(unique_pred)),  
        dtype=torch.int64,  
        device=labels_true.device
    )
    contingency.index_put_(
        (map_true, map_pred),  
        torch.ones_like(map_true, dtype=torch.int64),  
        accumulate=True
    )
    return contingency

def fspecial_gaussian_torch(win_size, sigma):
    """Create a two-dimensional Gaussian filter similar to MATLAB's fspecial('gaussian') function using PyTorch."""
    coords = torch.arange(-win_size // 2 + 1, win_size // 2 + 1, dtype=torch.float64)
    x, y = torch.meshgrid(coords, coords, indexing='ij')
    g = torch.exp(-((x ** 2 + y ** 2) / (2.0 * sigma ** 2)))
    g /= g.sum()
    kernel = g.reshape(1, 1, win_size, win_size).contiguous()
    return kernel

def ignore_nan(tensor):
    """Ignore NaNs in tensor and compute mean over valid channels"""
    not_nan_channel = ~torch.isnan(tensor)  # B,C
    tensor_without_nan = torch.nan_to_num(tensor, nan=0.0)
    return torch.sum(tensor_without_nan, dim=1).unsqueeze(1) / torch.sum(not_nan_channel, dim=1)

class FeaCD_Evaluator:
    def __init__(self):
        self.model = get_feaCD_backbone()

    @torch.no_grad()
    def motion_feature(self, prev_frame, cur_frame):
        prev_feature = self.model(prev_frame.unsqueeze(0).to(next(self.model.parameters()).device).to(torch.float32))
        cur_feature = self.model(cur_frame.unsqueeze(0).to(next(self.model.parameters()).device).to(torch.float32))
        return prev_feature - cur_feature

    @torch.no_grad()
    def pair_score(self, fusion_prev, fusion_cur, ref_prev_1, ref_cur_1, ref_prev_2, ref_cur_2):
        motion_fusion = self.motion_feature(fusion_prev, fusion_cur)
        motion_ref_1 = self.motion_feature(ref_prev_1, ref_cur_1)
        motion_ref_2 = self.motion_feature(ref_prev_2, ref_cur_2)

        cosine_1 = F.cosine_similarity(motion_fusion, motion_ref_1, dim=0)
        cosine_2 = F.cosine_similarity(motion_fusion, motion_ref_2, dim=0)
        return (1.0 - cosine_1).mean() + (1.0 - cosine_2).mean()

    @torch.no_grad()
    def evaluate(self, fusion_clip, source_clip_1, source_clip_2):
        scores = []
        for b in range(fusion_clip.shape[0]):
            pair_scores = []
            for t in range(1, fusion_clip.shape[1]):
                pair_scores.append(
                    self.pair_score(
                        fusion_clip[b, t - 1],
                        fusion_clip[b, t],
                        source_clip_1[b, t - 1],
                        source_clip_1[b, t],
                        source_clip_2[b, t - 1],
                        source_clip_2[b, t],
                    )
                )
            scores.append(torch.stack(pair_scores).mean().to(fusion_clip.device))
        return torch.stack(scores)

class MS2R_Evaluator:
    def __init__(
        self,
        device="cuda",
        raft_config_path="config/module/spring-S.json",
    ):
        """
        device: Default is GPU
        raft_config_path: Optical flow model configuration path
        """
        from src.model.raft import RAFT
        from src.model.RAFT_component.raft_utils import load_ckpt
        from src.model.utils import load_args_from_json

        self.device = device

        raft_args = load_args_from_json(raft_config_path)
        self.flow_net = RAFT(raft_args).to(device).eval()
        load_ckpt(self.flow_net, raft_args.path)

    @torch.no_grad()
    def compute_flow(self, img1, img2):
        return self.flow_net(img1, img2)["final"]

    @torch.no_grad()
    def compute_differential_flow(self, G0, G1, G2, R0, R1, R2):
        """Compute Differential Flow"""
        d_gen = self.compute_flow(G1, G2) - self.compute_flow(G0, G1)
        d_ref = self.compute_flow(R1, R2) - self.compute_flow(R0, R1)
        return d_gen - d_ref  # [1, 2, H, W]


    def compute_ms2r_metric(self, G_clip, R1_clip, R2_clip):
        """
        Outputs one smoothness value per sample

        G_clip:  [B, 3, C, H, W] -> Generated
        R1_clip: [B, 3, C, H, W] -> Reference 1
        R2_clip: [B, 3, C, H, W] -> Reference 2

        Returns:
            Tensor of shape [B]
        """
        B = G_clip.shape[0]
        all_metrics = []

        for k in range(B):
            G0, G1, G2 = G_clip[k]
            R10, R11, R12 = R1_clip[k]
            R20, R21, R22 = R2_clip[k]

            D1 = self.compute_differential_flow(
                G0.unsqueeze(0),
                G1.unsqueeze(0),
                G2.unsqueeze(0),
                R10.unsqueeze(0),
                R11.unsqueeze(0),
                R12.unsqueeze(0),
            )
            D2 = self.compute_differential_flow(
                G0.unsqueeze(0),
                G1.unsqueeze(0),
                G2.unsqueeze(0),
                R20.unsqueeze(0),
                R21.unsqueeze(0),
                R22.unsqueeze(0),
            )

            metric_val=0.5*(torch.mean(torch.abs(D1))+torch.mean(torch.abs(D2)))
            all_metrics.append(metric_val)

        return torch.stack(all_metrics)  # [B]

@lru_cache(maxsize=1)
def get_ms2r_evaluator():
    return MS2R_Evaluator()

@lru_cache(maxsize=1)
def get_feacd_evaluator():
    return FeaCD_Evaluator()

def Metric_MS2R(fusion_clip: torch.Tensor, source_clip_1: torch.Tensor, source_clip_2: torch.Tensor):
    return get_ms2r_evaluator().compute_ms2r_metric(fusion_clip, source_clip_1, source_clip_2)

def Metric_feaCD(fusion_clip: torch.Tensor, source_clip_1: torch.Tensor, source_clip_2: torch.Tensor):
    evaluator = get_feacd_evaluator()
    evaluator.model.to(fusion_clip.device)
    return evaluator.evaluate(fusion_clip.float(), source_clip_1.float(), source_clip_2.float())


def corr2_tensor(a, b):
    """Correlation between two images."""
    a = a.to(torch.float64) - torch.mean(a.to(torch.float64))
    b = b.to(torch.float64) - torch.mean(b.to(torch.float64))
    return torch.sum(a * b) / torch.sqrt(torch.sum(a * a) * torch.sum(b * b) + 1e-12)

def scd_tensor(a, b, f_img):
    """Sum of correlations of differences."""
    return corr2_tensor(f_img - b, a) + corr2_tensor(f_img - a, b)

def fspecial_gauss_1d(size, sigma, device):
    """1D Gaussian kernel on specified device."""
    coords = torch.arange(size, dtype=torch.float64, device=device)
    coords -= size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    return g.unsqueeze(0).unsqueeze(0)

def gaussian_filter(input_tensor, win):
    """Apply a separable Gaussian filter."""
    out = input_tensor
    c = input_tensor.shape[1]
    for i, s in enumerate(input_tensor.shape[2:]):
        if s >= win.shape[-1]:
            perms = list(range(win.ndim))
            perms[2 + i] = perms[-1]
            perms[-1] = 2 + i
            out = F.conv2d(out, weight=win.permute(perms), stride=1, padding=0, groups=c)
    return out

def ssim_core(x, y, data_range=255, win_size=11, win_sigma=1.5, k=(0.01, 0.03)):
    """Structural similarity and contrast."""
    c1 = (k[0] * data_range) ** 2
    c2 = (k[1] * data_range) ** 2
    win = fspecial_gauss_1d(win_size, win_sigma, x.device).repeat([x.shape[1], 1, 1, 1]).type_as(x)
    mu1 = gaussian_filter(x, win)
    mu2 = gaussian_filter(y, win)
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    sigma1_sq = gaussian_filter(x * x, win) - mu1_sq
    sigma2_sq = gaussian_filter(y * y, win) - mu2_sq
    sigma12 = gaussian_filter(x * y, win) - mu1_mu2
    cs_map = (2 * sigma12 + c2) / (sigma1_sq + sigma2_sq + c2)
    ssim_map = ((2 * mu1_mu2 + c1) / (mu1_sq + mu2_sq + c1)) * cs_map
    ssim_per_channel = torch.flatten(ssim_map, 2).mean(-1)
    cs = torch.flatten(cs_map, 2).mean(-1)
    return ssim_per_channel, cs

def ms_ssim_value(a, b):
    """Multi-scale structural similarity."""
    x = a.to(torch.float64).unsqueeze(0).unsqueeze(0)
    y = b.to(torch.float64).unsqueeze(0).unsqueeze(0)
    win_size = 11
    weights = torch.tensor([0.0448, 0.2856, 0.3001, 0.2363, 0.1333], dtype=x.dtype, device=x.device)
    mcs = []
    for i in range(weights.shape[0]):
        ssim_per_channel, cs = ssim_core(x, y)
        if i < weights.shape[0] - 1:
            mcs.append(F.relu(cs))
            padding = [s % 2 for s in x.shape[2:]]
            x = F.avg_pool2d(x, kernel_size=2, padding=padding)
            y = F.avg_pool2d(y, kernel_size=2, padding=padding)
    ssim_per_channel = F.relu(ssim_per_channel)
    mcs_and_ssim = torch.stack(mcs + [ssim_per_channel], dim=0)
    return torch.prod(mcs_and_ssim ** weights.reshape((-1, 1, 1)), dim=0).mean()


def Metric_SCD(batch, ref1, ref2):
    """Sum of correlations of differences."""
    with torch.no_grad():
        batch, ref1, ref2 = prepare_inputs(batch, ref1, ref2)
        results = []
        for b in range(batch.shape[0]):
            results.append(scd_tensor(ref1[b], ref2[b], batch[b]))
        return torch.stack(
            [r.to(batch.device) for r in results]
        )

def Metric_MS_SSIM(batch, ref1, ref2):
    """Multi-scale structural similarity."""
    with torch.no_grad():
        batch, ref1, ref2 = prepare_inputs(batch, ref1, ref2)
        results = []
        for b in range(batch.shape[0]):
            results.append(
                (ms_ssim_value(ref1[b], batch[b]) + ms_ssim_value(ref2[b], batch[b])) / 2
            )
        return torch.stack(
            [r.to(batch.device) for r in results]
        )


if __name__ == '__main__':
    from run import main
    main(['metrics'])
