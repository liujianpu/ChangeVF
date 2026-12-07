import torch
from torch import nn
from torch.nn import functional as F
from kornia.losses import SSIMLoss


def rgb_to_ycrcb(image):
    r, g, b = image[:,0], image[:,1], image[:,2]
    y = 0.299*r + 0.587*g + 0.114*b
    return torch.stack([y, (r-y)*0.713+0.5, (b-y)*0.564+0.5], dim=1).clamp(0,1)


def temporal_response(video):
    """Describe the amount of change and its progression across adjacent intervals."""
    velocity = video[:,2:] - video[:,:-2]
    acceleration = video[:,2:] - 2*video[:,1:-1] + video[:,:-2]
    return torch.cat([velocity, acceleration], dim=2).movedim(2,-1)


def segment_residual(point, start, end):
    direction = end-start
    length2 = direction.square().sum(-1)
    numerator = ((point-start)*direction).sum(-1)
    position = torch.zeros_like(length2)
    segment = length2 > 0
    position[segment] = numerator[segment] / length2[segment]
    nearest = start + position.clamp(0,1)[...,None]*direction
    return point-nearest


def response_set_distance(fused, infrared, visible):
    """Measure deviation from the admissible response set defined by both sources."""
    # Double precision protects nearly collinear source responses. The wedge
    # formula evaluates the Gram determinant as a sum of squares, avoiding
    # subtraction of two nearly equal squared inner products. No epsilon or
    # near-degeneracy threshold changes the source set.
    point = fused.double()
    ir, vis = infrared.detach().double(), visible.detach().double()
    first, second = torch.triu_indices(point.shape[-1],point.shape[-1],offset=1,
                                      device=point.device)

    def wedge(a,b):
        return a[...,first]*b[...,second] - a[...,second]*b[...,first]

    area = wedge(ir,vis)
    determinant = area.square().sum(-1)
    nondegenerate = determinant > 0
    alpha, beta = torch.zeros_like(determinant), torch.zeros_like(determinant)
    alpha[nondegenerate] = ((wedge(point,vis)*area).sum(-1)[nondegenerate]
                            / determinant[nondegenerate])
    beta[nondegenerate] = ((wedge(ir,point)*area).sum(-1)[nondegenerate]
                           / determinant[nondegenerate])
    inside_face = nondegenerate & (alpha >= 0) & (beta >= 0) & (alpha+beta <= 1)
    face_residual = point-alpha[...,None]*ir-beta[...,None]*vis
    origin = torch.zeros_like(ir)
    residuals = torch.stack([segment_residual(point,origin,ir),
                              segment_residual(point,origin,vis),
                              segment_residual(point,ir,vis)], dim=-2)
    # vector_norm uses the zero subgradient at a zero residual, without an epsilon.
    edge_distance = torch.linalg.vector_norm(residuals,dim=-1).min(-1).values
    face_distance = torch.linalg.vector_norm(face_residual,dim=-1)
    return torch.where(inside_face,face_distance,edge_distance).to(fused.dtype)


class FusionLoss(nn.Module):
    """Preserve spatial content while regulating unsupported fused temporal changes."""
    output_names = ('loss','loss_int','loss_grad','loss_color','loss_ssim','loss_ssr')

    def __init__(self, coef=(1,5,0.5), temporal_weight=10.0):
        super().__init__()
        self.coef = tuple(coef)
        self.temporal_weight = temporal_weight
        self.ssim = SSIMLoss(11, reduction='mean')
        self.register_buffer('sobel_x', torch.tensor([[-1.,0,1],[-2.,0,2],[-1.,0,1]]).view(1,1,3,3))
        self.register_buffer('sobel_y', torch.tensor([[-1.,-2,-1],[0.,0,0],[1.,2,1]]).view(1,1,3,3))

    def sobel(self, image):
        gx = F.conv2d(image,self.sobel_x,padding=1)
        gy = F.conv2d(image,self.sobel_y,padding=1)
        return gx.abs().mean(1,keepdim=True) + gy.abs().mean(1,keepdim=True)

    def spatial_loss(self, fused, infrared, visible):
        totals = [fused.new_zeros(()) for _ in range(4)]
        for t in range(3):
            f, ir, vis = [rgb_to_ycrcb(x) for x in (fused[:,t],infrared[:,t+1],visible[:,t+1])]
            intensity = F.l1_loss(f[:,:1],torch.maximum(ir[:,:1],vis[:,:1]))
            gradient = F.l1_loss(self.sobel(f[:,:1]),torch.maximum(self.sobel(ir[:,:1]),self.sobel(vis[:,:1])))
            color = F.l1_loss(f[:,1:],vis[:,1:])
            ssim = (self.ssim(f[:,:1],ir[:,:1])+self.ssim(f[:,:1],vis[:,:1]))*0.5
            totals = [a+b for a,b in zip(totals,(intensity,gradient,color,ssim))]
        return tuple(totals)

    def ssr_loss(self, fused, infrared, visible):
        """Allow source-supported transitions and penalize incompatible output fluctuations."""
        # Both sources define admissible changes, including mixtures and attenuation.
        z_f = temporal_response(fused)
        z_ir = temporal_response(infrared[:,1:4])
        z_vis = temporal_response(visible[:,1:4])
        distance = response_set_distance(z_f,z_ir,z_vis)
        # Penalize only the part of the fused response outside the admissible set.
        return distance.mean()

    def forward(self, fused, infrared, visible):
        intensity,gradient,color,ssim = self.spatial_loss(fused,infrared,visible)
        ssr = self.ssr_loss(fused,infrared,visible)
        loss = (self.coef[0]*(intensity+color) + self.coef[1]*gradient
                + self.coef[2]*ssim + self.temporal_weight*ssr)
        return dict(zip(self.output_names,(loss,intensity,gradient,color,ssim,ssr)))
