import argparse
import os
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import optim
from torch.nn import functional as F

from cvae_train import CVAE1D

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = os.path.join(SCRIPT_DIR, "models", "cvae1d_gaussian_best.pt")
DEFAULT_X_VALUES = [-1.0, 2.5, 4.0]

FIG_DIR = SCRIPT_DIR / "figure"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Analytic two-Gaussian reference (match data_generation.py if you change data)
MU0, SIG0 = 1.0, 1.5
MU1, SIG1 = 4.0, 1.5
RANGE_X_REF = 5.0
DEFAULT_X_VALUES = np.linspace(MU0-RANGE_X_REF, MU1+RANGE_X_REF, 100)

# Infer mean + error-bar styling (marker fill / edge / error line color per class)
INFER_PALETTE = (
    dict(marker_face="#7CB342", marker_edge="#33691E", err="#689F38"),
    dict(marker_face="#42A5F5", marker_edge="#0D47A1", err="#1976D2"),
)
LINE_CLASS_COLOR = ("#689F38", "#1976D2")  # analytic P(y=k|x), matches greens / blues above


def load_model(model_path, latent_size, class_size, device, hidden=64):
    model = CVAE1D(latent_size=latent_size, class_size=class_size, hidden=hidden).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def load_x_array(x_str: Optional[str], x_file: Optional[Path]) -> np.ndarray:
    if x_str is not None and x_str.strip():
        return np.array([float(s.strip()) for s in x_str.split(",") if s.strip()], dtype=np.float64)
    if x_file is not None:
        if not x_file.is_file():
            raise FileNotFoundError(x_file)
        lines = x_file.read_text(encoding="utf-8").splitlines()
        vals = [float(line.strip()) for line in lines if line.strip() and not line.strip().startswith("#")]
        return np.array(vals, dtype=np.float64)
    return np.array(DEFAULT_X_VALUES, dtype=np.float64)


def classification(model, data, device, n_sample=20, steps=200, infer_lr=1e-1, z_prior_lambda=1e-3):
    model.eval()
    data = data.to(device)
    batch_size = data.size(0)

    pseudolabel_logits = torch.zeros(
        batch_size * n_sample,
        model.class_size,
        device=device,
        requires_grad=True,
    )
    repeated_data = data.repeat_interleave(n_sample, dim=0)


    with torch.no_grad():
        init_c = F.softmax(pseudolabel_logits, dim=1)
        mu_z, logvar_z = model.encode(repeated_data, init_c)
        z_init = mu_z + torch.exp(0.5 * logvar_z) * torch.randn_like(mu_z)
    z = z_init.detach().requires_grad_(True)

    opt = optim.AdamW([pseudolabel_logits, z], lr=infer_lr)

    for k in range(steps):
        opt.zero_grad()
        normalized_pseudolabels = F.softmax(pseudolabel_logits, dim=1)
        recon_batch = model.decode(z, normalized_pseudolabels)
        mse = F.mse_loss(recon_batch, repeated_data, reduction="mean")
        z_reg1 = 0.5 * (z**2).mean() #||z||^2

        z_mean_per_dim = z.mean(dim=0)
        z_var_per_dim = z.var(dim=0, unbiased=False)
        z_reg2 = ((z_mean_per_dim**2).mean() + ((z_var_per_dim-1)**2).mean())#(mu_z**2)+ ((var_z-1)**2)

        z_reg3 = (z_mean_per_dim**2+z_var_per_dim**2-1+torch.log(z_var_per_dim**2)).mean()#(mu_z**2+var_z**2-1+log(var_z**2)).mean()

        z_reg = z_reg1
        loss = mse + z_prior_lambda * z_reg 
        loss.backward()
        opt.step()
        with torch.no_grad():
            pseudolabel_logits.add_(torch.sqrt(torch.tensor(infer_lr*0.95**k, device=device)) * torch.randn_like(pseudolabel_logits))
            z.add_(torch.sqrt(torch.tensor(infer_lr*0.95**k, device=device)) * torch.randn_like(z))

    with torch.no_grad():
        per = F.softmax(pseudolabel_logits, dim=1).view(batch_size, n_sample, model.class_size)
        mean_c = per.mean(dim=1)
        var_c = per.var(dim=1, unbiased=False)
        # z: (batch_size * n_sample, latent_size) — per-dim stats over all rows
        zd = z.detach()
        z_mean_per_dim = zd.mean(dim=0)
        z_var_per_dim = zd.var(dim=0, unbiased=True)
        per_np = per.detach().cpu().numpy()
    return mean_c, var_c, per_np, z_mean_per_dim, z_var_per_dim


def analytic_posterior_grid(mu0, sig0, mu1, sig1, range_x, n=500):
    """Equal priors: P(y=k|x) proportional to N(x|mu_k, sig_k^2)."""
    xg = np.linspace(min(mu0, mu1) - range_x, max(mu0, mu1) + range_x, n)
    d0 = np.exp(-0.5 * ((xg - mu0) / sig0) ** 2) / (sig0 * np.sqrt(2 * np.pi))
    d1 = np.exp(-0.5 * ((xg - mu1) / sig1) ** 2) / (sig1 * np.sqrt(2 * np.pi))
    s = d0 + d1
    p0 = d0 / s
    p1 = d1 / s
    return xg, p0, p1


def plot_infer_c_and_reference(
    xs, mean_c_np, var_c_np, mu0, sig0, mu1, sig1, range_x
):
    """
    Analytic posterior vs inferred softmax: mean marker + error bar ± σ across n_sample.
    mean_c_np, var_c_np: (n_x, class_size).
    """
    xg, p0, p1 = analytic_posterior_grid(mu0, sig0, mu1, sig1, range_x)

    xs_arr = np.asarray(xs, dtype=float)
    mean_c_np = np.asarray(mean_c_np, dtype=float)
    var_c_np = np.asarray(var_c_np, dtype=float)
    if mean_c_np.shape[0] != xs_arr.size or var_c_np.shape != mean_c_np.shape:
        raise ValueError(
            f"mean_c {mean_c_np.shape}, var_c {var_c_np.shape}, len(xs)={xs_arr.size}"
        )

    fig, ax = plt.subplots(figsize=(9.5, 4.75))
    fig.patch.set_facecolor("#FAFBFC")
    ax.set_facecolor("#F8F9FA")
    ax.plot(
        xg,
        p0,
        color=LINE_CLASS_COLOR[0],
        lw=2.6,
        label="analytic P(y=0|x)",
    )
    ax.plot(
        xg,
        p1,
        color=LINE_CLASS_COLOR[1],
        lw=2.6,
        label="analytic P(y=1|x)",
    )
    ax.grid(axis="both", linestyle="--", linewidth=0.7, alpha=0.42)
    ax.set_axisbelow(True)

    class_size = mean_c_np.shape[1]

    yerr = np.sqrt(np.clip(var_c_np, 0.0, None))

    for k in range(class_size):
        pal = INFER_PALETTE[k % len(INFER_PALETTE)]
        ax.errorbar(
            xs_arr,
            mean_c_np[:, k],
            yerr=yerr[:, k],
            fmt="o",
            markersize=4.5,
            markerfacecolor=pal["marker_face"],
            markeredgecolor=pal["marker_edge"],
            markeredgewidth=1.1,
            ecolor=pal["err"],
            elinewidth=1.35,
            capsize=4.0,
            capthick=1.35,
            zorder=5,
            label=f"infer c{k} mean ± σ (n_sample)",
        )

    ax.set_xlabel("x")
    ax.set_ylabel("class probability")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="best", framealpha=0.95)

    fig.tight_layout()
    out_pdf = FIG_DIR / "label_prediction.pdf"
    out_png = FIG_DIR / "label_prediction.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--latent", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--class-size", type=int, default=2)
    parser.add_argument("--x", type=str, default=None)
    parser.add_argument("--x-file", type=Path, default=None)
    parser.add_argument("--n-sample", type=int, default=50)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--infer-lr", type=float, default=0.05)
    parser.add_argument(
        "--z-prior-lambda",
        type=float,
        default=0.04,
    )
    parser.add_argument("--no-plot", action="store_true", help="Skip figure")
    args = parser.parse_args()

    if not os.path.isfile(args.model):
        raise FileNotFoundError(args.model)
    if args.class_size != 2:
        raise ValueError("Plotting supports class_size=2 only; extend colors/logic for more classes.")

    use_builtin_x = args.x is None and args.x_file is None
    xs = load_x_array(args.x, args.x_file)
    if xs.size == 0:
        raise ValueError("No valid x values")
    if use_builtin_x:
        print(f"Using DEFAULT_X_VALUES = {xs.tolist()}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(
        args.model,
        latent_size=args.latent,
        class_size=args.class_size,
        device=device,
        hidden=args.hidden,
    )

    data = torch.from_numpy(xs.astype(np.float32)).unsqueeze(1)
    mean_c, var_c, per_np, z_mean, z_var = classification(
        model,
        data,
        device,
        n_sample=args.n_sample,
        steps=args.steps,
        infer_lr=args.infer_lr,
        z_prior_lambda=args.z_prior_lambda,
    )
    c_np = mean_c.cpu().numpy()
    var_c_np = var_c.cpu().numpy()
    z_mean_np = z_mean.cpu().numpy()
    z_var_np = z_var.cpu().numpy()

    stats_path = FIG_DIR / "label_prediction_softmax_stats.npz"
    np.savez(stats_path, xs=xs, mean_c=c_np, var_c=var_c_np, per_softmax=per_np)
    print(f"Saved softmax stats to {stats_path} (mean_c, var_c, per_softmax)")

    print(f"mean c over n_sample={args.n_sample}, z_prior_lambda={args.z_prior_lambda}")
    print("z mean per dim:", z_mean_np)
    print("z var  per dim (unbiased):", z_var_np)
    print("z std  per dim:", np.sqrt(z_var_np))
    header = ["x"] + [f"c{k}" for k in range(model.class_size)] + [f"var_c{k}" for k in range(model.class_size)]
    print("\t".join(header))
    for i in range(len(xs)):
        cells = (
            [f"{xs[i]:.6g}"]
            + [f"{c_np[i, j]:.6f}" for j in range(model.class_size)]
            + [f"{var_c_np[i, j]:.6f}" for j in range(model.class_size)]
        )
        print("\t".join(cells))

    if not args.no_plot:
        plot_infer_c_and_reference(xs, c_np, var_c_np, MU0, SIG0, MU1, SIG1, RANGE_X_REF)


if __name__ == "__main__":
    main()
