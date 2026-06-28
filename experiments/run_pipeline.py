"""End-to-end pipeline driver.

Trains (or loads) the Vision Mamba classifier, a CNN surrogate, and the diffusion
purifier, then evaluates the five configurations C0-C4 under the attack battery, runs
the B/C/Delta sensitivity probe (H1), profiles latency, and writes results + sample
images for the figures.

Run:  python -m experiments.run_pipeline --config configs/smoke.yaml
"""
import os, sys, csv, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from common.config import base_arg_parser, load_config, seed_everything, get_device, save_json, ensure_dir
from common.metrics import accuracy, attack_success_rate, psnr, ssim, LPIPSWrapper
from common.profiling import count_params, measure_latency, try_flops
from data.datasets import get_dataloaders, eval_subset_loader, IMG_SIZE
from classifier.model import build_classifier, SmallCNN
from classifier.train import train_classifier, evaluate as clf_eval, save_ckpt as clf_save, load_ckpt as clf_load
from classifier.sensitivity import bc_delta_sensitivity
from purifier.unet import UNet
from purifier.diffusion import GaussianDiffusion
from purifier.purifier import Purifier, DefendedModel
from purifier.train import train_diffusion, save_ckpt as diff_save, load_ckpt as diff_load
from attacks.gradient import fgsm, pgd_linf
from attacks.adaptive import eot_pgd, bpda_pgd
from attacks.blackbox import square_attack_linf, transfer_attack
from attacks.eval_harness import n_evaluation

CONFIGS = {
    "C0_clean":        "none",
    "C1_standard":     "standard",
    "C2_accelerated":  "accelerated",
    "C3_structural":   "structural",
    "C4_full":         "full",
}


def build_purifier(diffusion, mode, cfg):
    p = cfg.purifier
    return Purifier(diffusion, mode=mode, t_star=p.get("t_star", 40),
                    ddim_steps=p.get("ddim_steps", 10), accel_steps=p.get("accel_steps", 1),
                    struct_strength=p.get("struct_strength", 0.5),
                    freq_cutoff=p.get("freq_cutoff", 0.5), freq_atten=p.get("freq_atten", 0.3))


@torch.no_grad()
def defended_clean_acc(defended, loader, device, draws=1):
    accs = []
    for _ in range(draws):
        c, n = 0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            c += (defended(x, differentiable=False).argmax(1) == y).sum().item(); n += x.size(0)
        accs.append(c / max(n, 1))
    return sum(accs) / len(accs)


def gather_subset(loader, device):
    xs, ys = [], []
    for x, y in loader:
        xs.append(x); ys.append(y)
    return torch.cat(xs).to(device), torch.cat(ys).to(device)


def robust_acc_from_adv(model_callable, x_adv, y):
    with torch.no_grad():
        return accuracy(model_callable(x_adv), y)


# ---- memory-bounded eval helpers ----
# The attacks and forward passes are applied in mini-batches so peak memory stays
# proportional to `bs`, not to the (paper-scale) eval subset size. This lets a
# >=1000-image subset run on a small GPU / modest RAM without OOM.
def _cat_attack(fn, model, x, y, bs, *args, **kwargs):
    outs = []
    for lo in range(0, x.size(0), bs):
        outs.append(fn(model, x[lo:lo + bs], y[lo:lo + bs], *args, **kwargs))
    return torch.cat(outs, 0)


def _robust_acc(model_callable, x_adv, y, bs):
    correct, n = 0, 0
    with torch.no_grad():
        for lo in range(0, x_adv.size(0), bs):
            pred = model_callable(x_adv[lo:lo + bs]).argmax(1)
            correct += (pred == y[lo:lo + bs]).sum().item()
            n += pred.size(0)
    return correct / max(n, 1)


def _purify_batched(purifier, x, bs, differentiable=False):
    outs = []
    for lo in range(0, x.size(0), bs):
        outs.append(purifier.purify(x[lo:lo + bs], differentiable=differentiable))
    return torch.cat(outs, 0)


def _lpips_batched(lpips, a, b, bs):
    tot, n = 0.0, 0
    for lo in range(0, a.size(0), bs):
        v = lpips(a[lo:lo + bs], b[lo:lo + bs])
        if v is None:
            return None
        m = a[lo:lo + bs].size(0)
        tot += float(v) * m
        n += m
    return tot / max(n, 1)


def _n_eval_batched(defended, x_adv, y, n_draws, bs):
    defended.eval()
    correct_counts = torch.zeros_like(y, dtype=torch.long)
    accs_sum = 0.0
    with torch.no_grad():
        for _ in range(n_draws):
            preds = []
            for lo in range(0, x_adv.size(0), bs):
                preds.append(defended(x_adv[lo:lo + bs], differentiable=False).argmax(1))
            ok = (torch.cat(preds, 0) == y)
            accs_sum += ok.float().mean().item()
            correct_counts += ok.long()
    return {"robust_acc_mean": accs_sum / max(n_draws, 1),
            "robust_acc_all_n": (correct_counts == n_draws).float().mean().item(),
            "n_draws": n_draws}


def main():
    args = base_arg_parser("Vision Mamba purification pipeline").parse_args()
    cfg = load_config(args.config, args.set)
    seed_everything(cfg.get("seed", 0))
    device = get_device(cfg.get("device", "cuda"))
    out_dir = ensure_dir(cfg.get("out_dir", "results"))
    ckpt_dir = ensure_dir(os.path.join(out_dir, "ckpts"))
    print(f"[run] device={device} dataset={cfg.data.dataset} seed={cfg.get('seed',0)}")

    # ---- data ----
    train_loader, test_loader, num_classes = get_dataloaders(cfg)
    img_size = IMG_SIZE.get(cfg.data.dataset, 32)
    eps = cfg.eval.get("eps", 8 / 255)
    sub = eval_subset_loader(test_loader, cfg.eval.get("subset", 64), cfg.data.batch_size)

    # ---- classifier (Vision Mamba) ----
    clf = build_classifier(cfg, num_classes, img_size).to(device)
    clf_path = os.path.join(ckpt_dir, "classifier.pt")
    if cfg.get("reuse_ckpt", False) and os.path.exists(clf_path):
        clf_load(clf, clf_path, device)
    else:
        train_classifier(clf, train_loader, test_loader, cfg, device)
        clf_save(clf, clf_path)
    clf.eval()

    # ---- CNN surrogate (for transfer + RQ6 comparator) ----
    surrogate = SmallCNN(width=cfg.classifier.get("surrogate_width", 32), num_classes=num_classes).to(device)
    sur_cfg = load_config(args.config, args.set); sur_cfg["classifier"]["name"] = "cnn"
    sur_cfg["classifier"]["epochs"] = max(1, cfg.classifier.get("epochs", 3) - 1)
    train_classifier(surrogate, train_loader, test_loader, sur_cfg, device)
    surrogate.eval()

    # ---- diffusion purifier ----
    unet = UNet(base=cfg.purifier.get("base_channels", 32), t_dim=cfg.purifier.get("t_dim", 128))
    diffusion = GaussianDiffusion(unet, timesteps=cfg.purifier.get("timesteps", 200)).to(device)
    diff_path = os.path.join(ckpt_dir, "diffusion.pt")
    if cfg.get("reuse_ckpt", False) and os.path.exists(diff_path):
        diff_load(diffusion, diff_path, device)
    else:
        train_diffusion(diffusion, train_loader, cfg, device)
        diff_save(diffusion, diff_path)
    diffusion.eval()

    lpips = LPIPSWrapper(device)
    x_sub, y_sub = gather_subset(sub, device)
    # mini-batch size for the memory-bounded eval (attacks + forwards run in chunks)
    eval_bs = int(cfg.eval.get("attack_batch", cfg.data.batch_size))
    rows = []
    samples = {}

    # ---- evaluate each configuration ----
    for cfg_name, mode in CONFIGS.items():
        if mode not in cfg.eval.get("configs", list(CONFIGS.values())):
            continue
        purifier = build_purifier(diffusion, mode, cfg)
        defended = DefendedModel(purifier, clf).to(device).eval()
        is_defended = mode != "none"
        model_callable = (lambda xx: clf(xx)) if not is_defended else (lambda xx: defended(xx, differentiable=False))

        clean_acc = clf_eval(clf, sub, device) if not is_defended else defended_clean_acc(defended, sub, device)

        # purification fidelity (purified-clean vs clean)
        with torch.no_grad():
            x_pur = _purify_batched(purifier, x_sub, eval_bs) if is_defended else x_sub
        fid_psnr = psnr(x_pur, x_sub); fid_ssim = ssim(x_pur, x_sub)
        fid_lpips = _lpips_batched(lpips, x_pur, x_sub, eval_bs)

        # ---- attacks ----
        results = {}
        steps = cfg.eval.get("pgd_steps", 10)
        eotk = cfg.eval.get("eot_samples", 4)
        nq = cfg.eval.get("square_queries", 200)

        if not is_defended:
            adv_fgsm = _cat_attack(fgsm, clf, x_sub, y_sub, eval_bs, eps)
            adv_pgd = _cat_attack(pgd_linf, clf, x_sub, y_sub, eval_bs, eps, steps=steps)
            adv_sq = _cat_attack(square_attack_linf, clf, x_sub, y_sub, eval_bs, eps, n_queries=nq)
            adv_tr = _cat_attack(transfer_attack, surrogate, x_sub, y_sub, eval_bs, eps, steps=steps)
            results["FGSM"] = _robust_acc(model_callable, adv_fgsm, y_sub, eval_bs)
            results["PGD"] = _robust_acc(model_callable, adv_pgd, y_sub, eval_bs)
            results["Square_bb"] = _robust_acc(model_callable, adv_sq, y_sub, eval_bs)
            results["Transfer"] = _robust_acc(model_callable, adv_tr, y_sub, eval_bs)
            samples.setdefault("clean", x_sub[:8].cpu())
        else:
            # primary adaptive: EOT-PGD with direct gradients (skip full-EOT on multi-step if configured)
            run_eot = not (mode == "standard" and not cfg.eval.get("eot_on_standard", True))
            if run_eot:
                adv_eot = _cat_attack(eot_pgd, defended, x_sub, y_sub, eval_bs, eps,
                                      steps=steps, eot_samples=eotk)
                results["EOT_PGD"] = _robust_acc(model_callable, adv_eot, y_sub, eval_bs)
                results.update({f"EOTPGD_{k}": v for k, v in
                                _n_eval_batched(defended, adv_eot, y_sub,
                                                cfg.eval.get("n_draws", 5), eval_bs).items()
                                if k.startswith("robust")})
            else:
                adv_eot = None
            adv_bpda = _cat_attack(bpda_pgd, defended, x_sub, y_sub, eval_bs, eps,
                                   steps=steps, eot_samples=max(1, eotk // 2))
            adv_sq = _cat_attack(square_attack_linf, model_callable, x_sub, y_sub, eval_bs, eps, n_queries=nq)
            adv_tr = _cat_attack(transfer_attack, surrogate, x_sub, y_sub, eval_bs, eps, steps=steps)
            results["BPDA_PGD"] = _robust_acc(model_callable, adv_bpda, y_sub, eval_bs)
            results["Square_bb"] = _robust_acc(model_callable, adv_sq, y_sub, eval_bs)
            results["Transfer"] = _robust_acc(model_callable, adv_tr, y_sub, eval_bs)
            if mode == "full":
                strongest = adv_eot if adv_eot is not None else adv_bpda
                with torch.no_grad():
                    samples["adv"] = strongest[:8].cpu()
                    samples["purified"] = purifier.purify(strongest[:8], differentiable=False).cpu()

        # ---- profiling ----
        lat_fn = (lambda xx: clf(xx)) if not is_defended else (lambda xx: defended(xx, differentiable=False))
        with torch.no_grad():
            _, ms_per_img = measure_latency(lat_fn, x_sub[:cfg.data.batch_size], device,
                                            warmup=1, iters=cfg.eval.get("latency_iters", 5))

        row = {"config": cfg_name, "mode": mode, "clean_acc": round(clean_acc, 4),
               "latency_ms_per_img": round(ms_per_img, 3),
               "purify_psnr": round(fid_psnr, 3), "purify_ssim": round(fid_ssim, 4),
               "purify_lpips": (round(fid_lpips, 4) if fid_lpips is not None else "na")}
        for k, v in results.items():
            row[k] = round(v, 4) if isinstance(v, float) else v
        rows.append(row)
        print(f"[eval] {cfg_name:16s} clean={clean_acc:.3f} "
              + " ".join(f"{k}={row[k]}" for k in results) + f" lat={ms_per_img:.1f}ms")

    # ---- H1: B/C/Delta sensitivity ----
    sens = bc_delta_sensitivity(clf, sub, device,
                                noise_levels=tuple(cfg.eval.get("sensitivity_noise", [0.05, 0.1, 0.2])))
    save_json(sens, os.path.join(out_dir, "sensitivity_H1.json"))
    if sens:
        print("[H1] baseline acc {:.3f} | drops@0.1: ".format(sens["baseline"])
              + ", ".join(f"{t}={sens['drops'][t].get(0.1, sens['drops'][t][list(sens['drops'][t])[0]]):.3f}"
                          for t in sens["drops"]))

    # ---- provenance stamp (so results can NEVER be mistaken for paper-scale findings) ----
    ds = cfg.data.get("dataset", "?")
    subset = int(cfg.eval.get("subset", 0))
    is_synth = (ds == "synthetic")
    # "paper-scale" is a deliberately strict gate: real dataset + a large eval subset.
    paper_scale = (not is_synth) and subset >= 1000
    prov = {
        "dataset": ds,
        "synthetic_data": is_synth,
        "eval_subset_images": subset,
        "classifier_d_model": cfg.classifier.get("d_model"),
        "classifier_depth": cfg.classifier.get("depth"),
        "classifier_epochs": cfg.classifier.get("epochs"),
        "purifier_epochs": cfg.purifier.get("epochs"),
        "pgd_steps": cfg.eval.get("pgd_steps"),
        "eot_samples": cfg.eval.get("eot_samples"),
        "n_draws": cfg.eval.get("n_draws"),
        "device": str(device),
        "config_file": args.config,
        "paper_scale": paper_scale,
    }
    if paper_scale:
        warn = ("Real dataset and a >=1000-image eval subset. These are candidate "
                "paper-scale numbers, but confirm subset size, attack budget, and seeds "
                "match what you report.")
    else:
        reasons = []
        if is_synth: reasons.append("SYNTHETIC data (not a real benchmark)")
        if subset < 1000: reasons.append(f"tiny eval subset ({subset} images)")
        warn = ("!!! SMOKE / SMALL-SCALE OUTPUT -- NOT VALID RESULTS !!!  Reasons: "
                + "; ".join(reasons) + ".  Accuracies here are fractions over a handful of "
                "images and are meaningless as findings. DO NOT put these numbers in a paper. "
                "Regenerate with configs/cifar10_2gb.yaml (or larger) on a real dataset first.")
    prov["warning"] = warn

    # ---- write results ----
    csv_path = os.path.join(out_dir, "results.csv")
    keys = sorted({k for r in rows for k in r})
    ordered = ["config", "mode", "clean_acc"] + [k for k in keys if k not in ("config", "mode", "clean_acc")]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ordered); w.writeheader()
        for r in rows:
            w.writerow(r)
    save_json({"provenance": prov, "rows": rows, "sensitivity": sens, "eps": eps,
               "config_file": args.config}, os.path.join(out_dir, "results.json"))
    # A loud, human-first banner that sorts to the top of any directory listing.
    with open(os.path.join(out_dir, "PROVENANCE.txt"), "w") as f:
        f.write("=" * 78 + "\n")
        f.write(("PAPER-SCALE CANDIDATE" if paper_scale else "SMOKE / NOT PAPER-SCALE") + "\n")
        f.write("=" * 78 + "\n\n")
        f.write(warn + "\n\n")
        for k, v in prov.items():
            if k != "warning":
                f.write(f"{k:24s}: {v}\n")
    if samples:
        torch.save(samples, os.path.join(out_dir, "samples.pt"))
    print(f"[done] wrote {csv_path}  ({len(rows)} configs)")
    print("[provenance] " + ("PAPER-SCALE CANDIDATE" if paper_scale else "SMOKE / NOT PAPER-SCALE"))
    if not paper_scale:
        print("[provenance] " + warn)
    return csv_path


if __name__ == "__main__":
    main()
