"""Models for the seen / unseen experiments. All predict the same 5 values.

  A   RGB only           ImageNet ResNet-50, 3-channel input
  B   RGB + depth        ImageNet ResNet-50, 4-channel input (early fusion):
                         the first conv gets a 4th input channel whose weights
                         start as the mean of the pretrained RGB weights
  B+  RGB + depth        two branches (late fusion), stands in for the
                         "RGB-D fusion network" [2]: ResNet-50 on RGB,
                         ResNet-18 on depth (1 channel), features concatenated
                         and passed to a small MLP head. No ingredient input.

Experiment 3 (frozen backbones, RGB only, only the MLP head is trained):
  Afrozen  ImageNet ResNet-50, frozen        same network as A, but not fine-tuned
  Dino     DINOv2 ViT-B/14, frozen           self-supervised on 142M curated images;
                                             features = [CLS token, mean patch token]
Comparing Dino with Afrozen asks whether broader pretraining (not fine-tuning)
helps on unseen food. Only the head is saved in checkpoints (see head_only_state).
"""
import torch
import torch.nn as nn
import torchvision.models as tvm


def _resnet50(pretrained):
    return tvm.resnet50(weights="IMAGENET1K_V2" if pretrained else None)


def _resnet18(pretrained):
    return tvm.resnet18(weights="IMAGENET1K_V1" if pretrained else None)


def _widen_conv1(net, in_ch):
    """Replace conv1 to take `in_ch` channels, reusing the RGB filters."""
    old = net.conv1
    new = nn.Conv2d(in_ch, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
    with torch.no_grad():
        w = old.weight
        mean = w.mean(dim=1, keepdim=True)
        if in_ch == 1:
            new.weight.copy_(mean)
        else:
            new.weight[:, :3] = w
            new.weight[:, 3:] = mean.repeat(1, in_ch - 3, 1, 1)
    net.conv1 = new


class EarlyFusion(nn.Module):
    """Models A (3 channels) and B (4 channels)."""

    def __init__(self, in_ch, n_out, pretrained):
        super().__init__()
        self.net = _resnet50(pretrained)
        if in_ch != 3:
            _widen_conv1(self.net, in_ch)
        self.net.fc = nn.Linear(self.net.fc.in_features, n_out)

    def forward(self, x):
        return self.net(x)


class LateFusion(nn.Module):
    """Model B+: separate RGB and depth branches, fused before the head."""

    def __init__(self, n_out, pretrained):
        super().__init__()
        self.rgb = _resnet50(pretrained)
        self.rgb.fc = nn.Identity()                     # 2048-d
        self.dep = _resnet18(pretrained)
        _widen_conv1(self.dep, 1)
        self.dep.fc = nn.Identity()                     # 512-d
        self.head = nn.Sequential(
            nn.Linear(2048 + 512, 512), nn.ReLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(512, n_out))

    def forward(self, x):
        return self.head(torch.cat([self.rgb(x[:, :3]), self.dep(x[:, 3:4])], dim=1))


class FrozenBackbone(nn.Module):
    """Frozen feature extractor + trainable MLP head. The backbone stays in eval mode."""

    frozen_prefix = "backbone."

    def __init__(self, kind, n_out, pretrained):
        super().__init__()
        self.kind = kind
        if kind == "resnet50":
            self.backbone = _resnet50(pretrained)
            self.backbone.fc = nn.Identity()
            dim = 2048
        elif kind == "dinov2":
            self.backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", pretrained=pretrained)
            dim = 2 * self.backbone.embed_dim                         # CLS + mean patch token
        else:
            raise ValueError(kind)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.head = nn.Sequential(
            nn.Linear(dim, 512), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(512, n_out))

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()                                          # no BN/dropout updates
        return self

    def forward(self, x):
        with torch.no_grad():
            if self.kind == "dinov2":
                f = self.backbone.forward_features(x)
                feat = torch.cat([f["x_norm_clstoken"], f["x_norm_patchtokens"].mean(1)], dim=1)
            else:
                feat = self.backbone(x)
        return self.head(feat.float())


def head_only_state(model):
    """State dict without the frozen backbone (it is reloaded from the pretrained weights)."""
    sd = model.state_dict()
    prefix = getattr(model, "frozen_prefix", None)
    return {k: v for k, v in sd.items() if not (prefix and k.startswith(prefix))}


def build_model(name, n_out=5, pretrained=True):
    if name == "A":
        return EarlyFusion(3, n_out, pretrained)
    if name == "B":
        return EarlyFusion(4, n_out, pretrained)
    if name == "Bplus":
        return LateFusion(n_out, pretrained)
    if name == "Afrozen":
        return FrozenBackbone("resnet50", n_out, pretrained)
    if name == "Dino":
        return FrozenBackbone("dinov2", n_out, pretrained)
    raise ValueError(f"unknown model {name!r}; use A, B, Bplus, Afrozen or Dino")


def uses_depth(name):
    return name in ("B", "Bplus")
