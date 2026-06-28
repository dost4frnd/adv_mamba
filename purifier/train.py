"""Train the diffusion UNet (noise prediction). Purification quality scales with this
training; smoke runs do few steps (pipeline-correct but a weak denoiser), the 2 GB
config trains longer."""
import os
import torch
from common.config import Timer


def train_diffusion(diffusion, train_loader, cfg, device):
    diffusion.to(device)
    opt = torch.optim.AdamW(diffusion.model.parameters(), lr=cfg.purifier.get("lr", 2e-4))
    epochs = cfg.purifier.get("epochs", 3)
    max_steps = cfg.purifier.get("max_steps_per_epoch", None)
    use_amp = cfg.get("amp", False) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for ep in range(epochs):
        diffusion.train()
        running, n = 0.0, 0
        with Timer(device) as t:
            for i, (x, _) in enumerate(train_loader):
                if max_steps and i >= max_steps:
                    break
                x = x.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    loss = diffusion.p_losses(x)
                scaler.scale(loss).backward()
                scaler.step(opt); scaler.update()
                running += loss.item() * x.size(0); n += x.size(0)
        print(f"[diff] epoch {ep+1}/{epochs} mse {running/max(n,1):.4f} ({t.dt:.1f}s)")
    return diffusion


def save_ckpt(diffusion, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(diffusion.model.state_dict(), path)


def load_ckpt(diffusion, path, device):
    diffusion.model.load_state_dict(torch.load(path, map_location=device))
    return diffusion
