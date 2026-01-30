import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    """
    Standard Convolutional Block: Conv3x3 -> BN -> ReLU -> Conv3x3 -> BN -> ReLU
    """
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.block(x)

class AttentionGate(nn.Module):
    """
    Attention Gate for U-Net skip connections.
    Filters features from the encoder before concatenating with the decoder.
    """
    def __init__(self, ch):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Conv2d(ch, ch // 2, 1),
            nn.BatchNorm2d(ch // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch // 2, 1, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        att = self.attention(x)
        return x * att

class AdvancedUNet(nn.Module):
    """
    LambdaNet Architecture:
    A 4-level U-Net with Attention Gates and Multi-scale Fusion Heads.
    It predicts the raw logits 'z' which are later mapped to the lambda map.
    """
    def __init__(self, in_ch=1, base_ch=64, depth=4):
        super().__init__()
        self.depth = depth
        C = base_ch

        # --- Encoder ---
        self.enc1 = ConvBlock(in_ch, C);     self.down1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(C, C*2);       self.down2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock(C*2, C*4);     self.down3 = nn.MaxPool2d(2)
        self.enc4 = ConvBlock(C*4, C*8);     self.down4 = nn.MaxPool2d(2)

        # --- Bottleneck ---
        self.bottleneck = ConvBlock(C*8, C*16)

        # --- Decoder (with Attention) ---
        self.up4 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.att4 = AttentionGate(C*8)
        self.dec4 = ConvBlock(C*16 + C*8, C*8)

        self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.att3 = AttentionGate(C*4)
        self.dec3 = ConvBlock(C*8 + C*4, C*4)

        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.att2 = AttentionGate(C*2)
        self.dec2 = ConvBlock(C*4 + C*2, C*2)

        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.att1 = AttentionGate(C)
        self.dec1 = ConvBlock(C*2 + C, C)

        # --- Multiscale Heads ---
        # Predictions from different resolutions are fused to capture global and local context.
        self.head_full = nn.Conv2d(C, 1, 1)
        self.head_half = nn.Conv2d(C*2, 1, 1)
        self.head_quarter = nn.Conv2d(C*4, 1, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x); d1 = self.down1(e1)
        e2 = self.enc2(d1); d2 = self.down2(e2)
        e3 = self.enc3(d2); d3 = self.down3(e3)
        e4 = self.enc4(d3); d4 = self.down4(e4)

        b = self.bottleneck(d4)

        # Decoder
        u4 = self.up4(b)
        e4_att = self.att4(e4)
        d4_dec = self.dec4(torch.cat([u4, e4_att], dim=1))

        u3 = self.up3(d4_dec)
        e3_att = self.att3(e3)
        d3_dec = self.dec3(torch.cat([u3, e3_att], dim=1))

        u2 = self.up2(d3_dec)
        e2_att = self.att2(e2)
        d2_dec = self.dec2(torch.cat([u2, e2_att], dim=1))

        u1 = self.up1(d2_dec)
        e1_att = self.att1(e1)
        d1_dec = self.dec1(torch.cat([u1, e1_att], dim=1))

        # Multiscale Fusion
        out_full = self.head_full(d1_dec)
        out_half = F.interpolate(self.head_half(d2_dec), scale_factor=2, mode='bilinear')
        out_quart = F.interpolate(self.head_quarter(d3_dec), scale_factor=4, mode='bilinear')

        # Weighted sum of multi-scale outputs
        logits = 0.6 * out_full + 0.3 * out_half + 0.1 * out_quart
        return logits

def map_logits_to_lambda(logits, lambda_min=0.01, lambda_max_current=2.0):
    """
    Exponential Mapping Strategy (Eq. 1 in ISBI Paper).
    Maps raw logits to the valid lambda range [lambda_min, lambda_max_current].
    Includes per-image normalization for stability.
    """
    # 1. Safety: Handle NaNs
    if torch.isnan(logits).any():
        logits = torch.nan_to_num(logits, nan=0.0)

    # 2. Apply Exponential (clamped to prevent overflow)
    exp_logits = torch.exp(torch.clamp(logits, max=10.0))

    # 3. Per-Image Normalization
    min_val = exp_logits.amin(dim=(2, 3), keepdim=True)
    max_val = exp_logits.amax(dim=(2, 3), keepdim=True)

    denom = max_val - min_val
    denom = torch.clamp(denom, min=1e-6) # Avoid division by zero

    norm_exp = (exp_logits - min_val) / denom

    # 4. Scale to Target Range
    lam_map = lambda_min + (lambda_max_current - lambda_min) * norm_exp

    return lam_map
