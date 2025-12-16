import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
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

    def forward(self, x):
        return self.block(x)


class AttentionGate(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Conv2d(ch, ch // 2, 1),
            nn.BatchNorm2d(ch // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch // 2, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        att = self.attention(x)
        return x * att, att


class AdvancedUNet(nn.Module):
    def __init__(
        self,
        in_ch=1,
        base_ch=64,
        depth=4,
        use_attention=True,
        use_multiscale=True,
        init_gain=1.5,
        init_bias=0.2,
    ):
        super().__init__()
        assert depth in (2, 3, 4)
        C = base_ch
        self.depth = depth
        self.use_attention = use_attention
        self.use_multiscale = use_multiscale
        self.init_gain = init_gain
        self.init_bias = init_bias

        self.enc1 = ConvBlock(in_ch, C)
        self.down1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(C, C * 2)
        self.down2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock(C * 2, C * 4)
        self.down3 = nn.MaxPool2d(2)

        if depth >= 4:
            self.enc4 = ConvBlock(C * 4, C * 8)
            self.down4 = nn.MaxPool2d(2)
            self.bottleneck = ConvBlock(C * 8, C * 16)
            self.up4 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            self.dec4 = ConvBlock(C * 16 + C * 8, C * 8)
            dec3_in = C * 8 + C * 4
        else:
            self.enc4, self.down4 = None, None
            self.bottleneck = ConvBlock(C * 4, C * 8)
            dec3_in = C * 8 + C * 4

        self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec3 = ConvBlock(dec3_in, C * 4)
        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec2 = ConvBlock(C * 4 + C * 2, C * 2)
        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = ConvBlock(C * 2 + C, C)

        if use_attention:
            self.att1 = AttentionGate(C)
            self.att2 = AttentionGate(C * 2)
            self.att3 = AttentionGate(C * 4)
            if depth >= 4:
                self.att4 = AttentionGate(C * 8)

        if use_multiscale:
            self.head_full = nn.Conv2d(C, 1, kernel_size=1)
            self.head_half = nn.Conv2d(C * 2, 1, kernel_size=1)
            self.head_quarter = nn.Conv2d(C * 4, 1, kernel_size=1)
        else:
            self.head_conv = nn.Conv2d(C, 1, kernel_size=1)

        self.head_tanh = nn.Tanh()
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        if self.use_multiscale:
            for head in [self.head_full, self.head_half, self.head_quarter]:
                nn.init.xavier_uniform_(head.weight, gain=self.init_gain)
                if head.bias is not None:
                    nn.init.constant_(head.bias, self.init_bias)
        else:
            nn.init.xavier_uniform_(self.head_conv.weight, gain=self.init_gain)
            if self.head_conv.bias is not None:
                nn.init.constant_(self.head_conv.bias, self.init_bias)

    def forward(self, x):
        e1 = self.enc1(x)
        if self.use_attention:
            e1, _ = self.att1(e1)
        d1 = self.down1(e1)

        e2 = self.enc2(d1)
        if self.use_attention:
            e2, _ = self.att2(e2)
        d2 = self.down2(e2)

        e3 = self.enc3(d2)
        if self.use_attention:
            e3, _ = self.att3(e3)
        d3 = self.down3(e3)

        if self.depth >= 4:
            e4 = self.enc4(d3)
            if self.use_attention:
                e4, _ = self.att4(e4)
            d4 = self.down4(e4)
            b = self.bottleneck(d4)

            u4 = self.up4(b)
            z4 = torch.cat([u4, e4], dim=1)
            d4_dec = self.dec4(z4)
        else:
            b = self.bottleneck(d3)
            d4_dec = b

        u3 = self.up3(d4_dec)
        z3 = torch.cat([u3, e3], dim=1)
        d3_dec = self.dec3(z3)

        u2 = self.up2(d3_dec)
        z2 = torch.cat([u2, e2], dim=1)
        d2_dec = self.dec2(z2)

        u1 = self.up1(d2_dec)
        z1 = torch.cat([u1, e1], dim=1)
        d1_dec = self.dec1(z1)

        if self.use_multiscale:
            logits_full = self.head_full(d1_dec)
            logits_half = self.head_half(d2_dec)
            logits_quarter = self.head_quarter(d3_dec)

            logits_half_up = F.interpolate(
                logits_half, scale_factor=2, mode="bilinear", align_corners=False
            )
            logits_quarter_up = F.interpolate(
                logits_quarter, scale_factor=4, mode="bilinear", align_corners=False
            )

            logits = 0.5 * logits_full + 0.3 * logits_half_up + 0.2 * logits_quarter_up
        else:
            logits = self.head_conv(d1_dec)

        logits = self.head_tanh(logits)
        return logits


def build_lambdanet_from_cfg(cfg):
    in_ch = 3 if bool(getattr(cfg.data, "use_2_5d", False)) else 1
    base_ch = int(getattr(cfg.model.lambdanet, "base_ch", 64))
    depth = int(getattr(cfg.model.lambdanet, "depth", 4))
    use_attention = bool(getattr(cfg.model.lambdanet, "use_attention", True))
    use_multiscale = bool(getattr(cfg.model.lambdanet, "use_multiscale", True))

    init_gain = float(getattr(cfg.lambdamap, "init_gain", 1.5))
    init_bias = float(getattr(cfg.lambdamap, "init_bias", 0.2))

    return AdvancedUNet(
        in_ch=in_ch,
        base_ch=base_ch,
        depth=depth,
        use_attention=use_attention,
        use_multiscale=use_multiscale,
        init_gain=init_gain,
        init_bias=init_bias,
    )
