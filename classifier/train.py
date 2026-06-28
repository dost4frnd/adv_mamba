"""Train / load the classifier."""
import os
import torch
import torch.nn as nn
from common.config import Timer


def train_classifier(model, train_loader, test_loader, cfg, device):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.classifier.get("lr", 3e-3),
                            weight_decay=cfg.classifier.get("wd", 5e-2))
    epochs = cfg.classifier.get("epochs", 3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    crit = nn.CrossEntropyLoss()
    use_amp = cfg.get("amp", False) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for ep in range(epochs):
        model.train()
        running, seen, correct = 0.0, 0, 0
        with Timer(device) as t:
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    logits = model(x)
                    loss = crit(logits, y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                running += loss.item() * x.size(0)
                seen += x.size(0)
                correct += (logits.argmax(1) == y).sum().item()
        sched.step()
        acc = evaluate(model, test_loader, device)
        print(f"[clf] epoch {ep+1}/{epochs} loss {running/max(seen,1):.3f} "
              f"train_acc {correct/max(seen,1):.3f} test_acc {acc:.3f} ({t.dt:.1f}s)")
    return model


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, seen = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        seen += x.size(0)
    return correct / max(seen, 1)


def save_ckpt(model, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(model.state_dict(), path)


def load_ckpt(model, path, device):
    model.load_state_dict(torch.load(path, map_location=device))
    return model
