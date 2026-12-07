import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


class SDRALayer(nn.Module):
    """Use the sign relations of adjacent changes to guide current-detail aggregation."""

    def __init__(self, dim, num_heads=4, window_size=16, shift_size=0, bias=True):
        super().__init__()
        self.dim = dim
        self.half = dim//2
        self.num_heads = num_heads
        self.head_dim = self.half//num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.change_proj = nn.Conv2d(dim, self.half, 1, bias=False)
        self.value_proj = nn.Conv2d(dim, dim, 1, bias=bias)
        self.out_proj = nn.Conv2d(dim, dim, 1, bias=True)

    def _to_heads(self, feature):
        m, channels, h, w = feature.shape
        return feature.flatten(2).transpose(1, 2).reshape(
            m, h*w, self.num_heads, channels//self.num_heads).permute(0, 2, 1, 3).contiguous()

    def _from_heads(self, feature, h, w):
        m = feature.shape[0]
        return feature.permute(0, 2, 1, 3).reshape(
            m, h*w, self.half).transpose(1, 2).reshape(m, self.half, h, w)

    def _partition_windows(self, feature):
        m, c, h, w = feature.shape
        size = self.window_size
        return feature.reshape(m, c, h//size, size, w//size, size).permute(
            0, 2, 4, 1, 3, 5).reshape(-1, c, size, size)

    def _reverse_windows(self, windows, m, h, w):
        size = self.window_size
        return windows.reshape(m, h//size, w//size, -1, size, size).permute(
            0, 3, 1, 4, 2, 5).reshape(m, -1, h, w)

    def _window_mask(self, m, h, w, padded_h, padded_w, shift_h, shift_w, device):
        if h == padded_h and w == padded_w and shift_h == shift_w == 0:
            return None
        yy = torch.arange(padded_h, device=device)[:, None]
        xx = torch.arange(padded_w, device=device)[None, :]
        valid = ((yy < h) & (xx < w))[None, None]
        # Regions represent noncyclic windows beginning at (shift_h, shift_w).
        # Roll them with Q/K/V: wrapped opposite edges then have different IDs.
        region = ((yy-shift_h)//self.window_size * (padded_w//self.window_size+1)
                  + (xx-shift_w)//self.window_size)[None, None]
        valid = torch.roll(valid, (-shift_h, -shift_w), (-2, -1))
        region = torch.roll(region, (-shift_h, -shift_w), (-2, -1))
        valid = self._partition_windows(valid).flatten(1)
        region = self._partition_windows(region).flatten(1)
        allowed = region[:, :, None] == region[:, None, :]
        # Real queries cannot read padded keys. Padded queries retain their own
        # region, including themselves, and are discarded when cropping output.
        allowed = allowed & (valid[:, None, :] | ~valid[:, :, None])
        n_windows, tokens = valid.shape
        return allowed[None, :, None].expand(m, -1, -1, -1, -1).reshape(
            m*n_windows, 1, tokens, tokens)

    def _attention(self, query, key, value, mask=None):
        # Concatenated +/- coordinates implement a sum of polarity dot products.
        # Scale by the original change head dimension, not its concatenated size.
        if query.is_cuda:
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                return F.scaled_dot_product_attention(query.float(), key.float(), value.float(),
                    attn_mask=mask, dropout_p=0.0, scale=self.head_dim**-0.5)
        return F.scaled_dot_product_attention(query.float(), key.float(), value.float(),
                    attn_mask=mask, dropout_p=0.0, scale=self.head_dim**-0.5)

    def forward(self, current_detail, next_detail_change, previous_detail_change):
        m, _, h, w = current_detail.shape
        query = self.change_proj(previous_detail_change)
        key = self.change_proj(next_detail_change)
        value = self.value_proj(current_detail)
        size = self.window_size
        pad_h, pad_w = (-h) % size, (-w) % size
        padded_h, padded_w = h+pad_h, w+pad_w
        shift_h = self.shift_size if padded_h > size else 0
        shift_w = self.shift_size if padded_w > size else 0
        query, key, value = [F.pad(x, (0, pad_w, 0, pad_h)) for x in (query, key, value)]
        query, key, value = [torch.roll(x, (-shift_h, -shift_w), (-2, -1))
                             for x in (query, key, value)]
        mask = self._window_mask(m, h, w, padded_h, padded_w, shift_h, shift_w, query.device)
        query, key, value = [self._to_heads(self._partition_windows(x)) for x in (query, key, value)]
        q_pos, q_neg = query.relu(), (-query).relu()
        k_pos, k_neg = key.relu(), (-key).relu()
        q_polarity = torch.cat([q_pos, q_neg], dim=-1)
        value_same, value_opposite = value.chunk(2, dim=-1)
        same = self._attention(q_polarity, torch.cat([k_pos, k_neg], dim=-1), value_same, mask)
        opposite = self._attention(q_polarity, torch.cat([k_neg, k_pos], dim=-1), value_opposite, mask)
        combined = torch.cat([self._from_heads(same, size, size),
                              self._from_heads(opposite, size, size)], dim=1)
        combined = self._reverse_windows(combined, m, padded_h, padded_w)
        combined = torch.roll(combined, (shift_h, shift_w), (-2, -1))[..., :h, :w]
        return current_detail + self.out_proj(combined.to(current_detail.dtype))


class SDRA(nn.Module):
    """Refine motion-related detail through complementary sign pairings and shifted windows."""

    def __init__(self, dim, num_heads=4, window_size=16):
        super().__init__()
        self.regular = SDRALayer(dim, num_heads, window_size, 0)
        self.shifted = SDRALayer(dim, num_heads, window_size, window_size//2)

    def forward(self, current_detail, next_detail_change, previous_detail_change):
        refined = self.regular(current_detail, next_detail_change, previous_detail_change)
        return self.shifted(refined, next_detail_change, previous_detail_change)
