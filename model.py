import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """(Convolution -> BatchNorm -> ReLU) * 2 with Spatial Dropout for MC Inference."""

    def __init__(self, in_channels: int, out_channels: int, dropout_p: float = 0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout_p),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MCDropoutUNet(nn.Module):
    """2D Multimodal U-Net supporting Monte Carlo Dropout uncertainty estimation."""

    def __init__(self, in_channels: int = 4, out_channels: int = 1, dropout_p: float = 0.2):
        super().__init__()
        self.enc1 = DoubleConv(in_channels, 32, dropout_p)
        self.enc2 = DoubleConv(32, 64, dropout_p)
        self.enc3 = DoubleConv(64, 128, dropout_p)
        self.bottleneck = DoubleConv(128, 256, dropout_p)

        self.pool = nn.MaxPool2d(2)

        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(256, 128, dropout_p)

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(128, 64, dropout_p)

        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(64, 32, dropout_p)

        self.head = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)

    def enable_mc_dropout(self) -> None:
        """Keep model in eval mode (freezing BatchNorm) while activating Dropout2d."""
        self.eval()
        for module in self.modules():
            if isinstance(module, nn.Dropout2d):
                module.train()

    @torch.no_grad()
    def predict_with_uncertainty(
        self, x: torch.Tensor, num_passes: int = 15
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Runs T stochastic forward passes to compute mean probability and predictive entropy."""
        self.enable_mc_dropout()
        preds = []
        for _ in range(num_passes):
            logits = self.forward(x)
            preds.append(torch.sigmoid(logits))

        stacked = torch.stack(preds, dim=0)
        mean_probs = stacked.mean(dim=0)

        eps = 1e-7
        p = torch.clamp(mean_probs, eps, 1.0 - eps)
        entropy = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p)) / torch.log(torch.tensor(2.0))
        return mean_probs, entropy
