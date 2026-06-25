import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import norm, truncnorm

SCRIPT_DIR = Path(__file__).resolve().parent
FIG_DIR = SCRIPT_DIR / 'figure'
FIG_DIR.mkdir(parents=True, exist_ok=True)

MU0, SIGMA0 = 1.0, 1.5
MU1, SIGMA1 = 4.0, 1.5


def no_overlap_quantiles(mu0: float, sigma0: float,
                         mu1: float, sigma1: float) -> tuple[float, float, float, float]:
    """Return (q0_low, q0_high, q1_low, q1_high) so class 0 and class 1 don't overlap.

    Finds the decision boundary x* where N(x|mu0,sigma0) = N(x|mu1,sigma1) and lying
    between the two means, then converts it to the corresponding quantile for each class.
    """
    if np.isclose(sigma0, sigma1):
        threshold = (mu0 + mu1) / 2.0
    else:
        a = 1 / (2 * sigma0**2) - 1 / (2 * sigma1**2)
        b = mu1 / sigma1**2 - mu0 / sigma0**2
        c = mu0**2 / (2 * sigma0**2) - mu1**2 / (2 * sigma1**2) - np.log(sigma1 / sigma0)
        roots = np.sort(np.roots([a, b, c]))
        between = roots[(roots > min(mu0, mu1)) & (roots < max(mu0, mu1))]
        if len(between) == 0:
            raise ValueError("Could not find a threshold between the two means.")
        threshold = float(between[0])

    print(f"decision threshold: {threshold:.6f}")
    q0_high = float(norm.cdf((threshold - mu0) / sigma0))   # P(X < threshold | class 0)
    q1_low  = float(norm.cdf((threshold - mu1) / sigma1))   # P(X < threshold | class 1)
    return 0.0, q0_high, q1_low, 1.0


def generate_class_data(mu: float, sigma: float, q_low: float, q_high: float,
                        n: int, seed: int | None = None) -> np.ndarray:
    """Sample n points from N(mu, sigma²) restricted to [q_low, q_high] quantile range.

    q_low=0.0 and q_high=1.0 gives an unconstrained Gaussian.
    """
    if not (0.0 <= q_low < q_high <= 1.0):
        raise ValueError(f"Need 0 <= q_low < q_high <= 1, got [{q_low}, {q_high}]")
    a = norm.ppf(q_low)   # -inf when q_low == 0
    b = norm.ppf(q_high)  # +inf when q_high == 1
    return truncnorm.rvs(a=a, b=b, loc=mu, scale=sigma, size=n, random_state=seed)


def plot_density(mu0, sigma0, mu1, sigma1,
                 q0_low, q0_high, q1_low, q1_high,
                 out_stem: Path) -> None:
    range_x = 8
    x = np.linspace(mu0 - range_x, mu1 + range_x, 500)
    d0 = norm.pdf(x, mu0, sigma0)
    d1 = norm.pdf(x, mu1, sigma1)

    fig, ax = plt.subplots()
    ax.plot(x, d0, color='green', label='y = 0')
    ax.plot(x, d1, color='C0',   label='y = 1')

    for (mu, sigma, d, ql, qh, color) in [
        (mu0, sigma0, d0, q0_low, q0_high, 'green'),
        (mu1, sigma1, d1, q1_low, q1_high, 'C0'),
    ]:
        lo = norm.ppf(ql, mu, sigma)
        hi = norm.ppf(qh, mu, sigma)
        label = f'y={0 if color == "green" else 1} [{ql:.2f}, {qh:.2f}]'
        ax.fill_between(x, d, where=(x >= lo) & (x <= hi),
                        alpha=0.3, color=color, label=label)

    ax.set_xlabel('x')
    ax.set_ylabel('density')
    ax.legend()
    fig.savefig(out_stem.with_suffix('.pdf'))
    fig.savefig(out_stem.with_suffix('.png'), dpi=200)
    plt.show()
    plt.close(fig)


def plot_data_hist(x0, x1, mu0, sigma0, mu1, sigma1,
                   q0_low, q0_high, q1_low, q1_high,
                   out_stem: Path) -> None:
    range_x = 8
    x = np.linspace(mu0 - range_x, mu1 + range_x, 500)
    d0 = norm.pdf(x, mu0, sigma0)
    d1 = norm.pdf(x, mu1, sigma1)

    prob0 = q0_high - q0_low
    prob1 = q1_high - q1_low

    fig, ax = plt.subplots()
    _, _, patches0 = ax.hist(x0, bins=100, alpha=0.45, density=True, color='green')
    _, _, patches1 = ax.hist(x1, bins=100, alpha=0.45, density=True, color='C0')

    for p in patches0:
        p.set_height(p.get_height() * prob0)
    for p in patches1:
        p.set_height(p.get_height() * prob1)

    ax.plot(x, d0, color='green', lw=2)
    ax.plot(x, d1, color='C0', lw=2)
    ax.set_xlabel('x', fontsize=12)
    ax.set_ylabel('Density function', fontsize=12)
    ax.tick_params(axis='both', labelsize=12)
    ax.set_ylim(0, 0.4)
    # ncol fills column-first; order handles so rows read left-to-right.
    legend_handles = [
        Line2D([0], [0], linestyle='None', marker='None',
               label='Probability density function:'),
        Line2D([0], [0], linestyle='None', marker='None', label='Histogram of data:'),
        Line2D([0], [0], color='green', lw=2, label='Class 0'),
        Patch(facecolor='green', alpha=0.45, edgecolor='green', label='Class 0'),
        Line2D([0], [0], color='C0', lw=2, label='Class 1'),
        Patch(facecolor='C0', alpha=0.45, edgecolor='C0', label='Class 1'),
    ]
    ax.legend(handles=legend_handles, ncol=3, loc='upper right', framealpha=0.9)
    fig.savefig(out_stem.with_suffix('.pdf'))
    fig.savefig(out_stem.with_suffix('.png'), dpi=200)
    plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description='Generate Gaussian-mixture data from per-class quantile ranges.'
    )
    parser.add_argument('--q0', type=float, nargs=2, default=[0.17, 0.83],
                        metavar=('LOW', 'HIGH'),
                        help='Quantile range for class 0 (default: 0.0 1.0)')
    parser.add_argument('--q1', type=float, nargs=2, default=[0.17, 0.83],
                        metavar=('LOW', 'HIGH'),
                        help='Quantile range for class 1 (default: 0.0 1.0)')
    parser.add_argument('--no-overlap', action='store_true',
                        help='Auto-compute non-overlapping quantile ranges from the decision boundary')
    parser.add_argument('--n',  type=int, default=20000,
                        help='Samples per class (default 20000)')
    parser.add_argument('--out', type=str, default='Gaussian_mixture_data.npy',
                        help='Output .npy path (default Gaussian_mixture_data.npy)')
    parser.add_argument('--no-plot', action='store_true', help='Skip figures')
    args = parser.parse_args()

    if args.no_overlap:
        q0_low, q0_high, q1_low, q1_high = no_overlap_quantiles(MU0, SIGMA0, MU1, SIGMA1)
    else:
        q0_low, q0_high = args.q0
        q1_low, q1_high = args.q1
    print(f"class 0 quantile range: [{q0_low}, {q0_high}]")
    print(f"class 1 quantile range: [{q1_low}, {q1_high}]")
    print(f"n per class: {args.n}")

    if not args.no_plot:
        plot_density(MU0, SIGMA0, MU1, SIGMA1,
                     q0_low, q0_high, q1_low, q1_high,
                     FIG_DIR / 'Gaussian_mixture_density')

    x0 = generate_class_data(MU0, SIGMA0, q0_low, q0_high, args.n, seed=0)
    x1 = generate_class_data(MU1, SIGMA1, q1_low, q1_high, args.n, seed=1)

    x_data = np.concatenate([x0, x1])
    y_data = np.concatenate([np.zeros(args.n, dtype=int),
                              np.ones(args.n,  dtype=int)])
    data = np.column_stack((x_data, y_data))

    save_path = SCRIPT_DIR / args.out
    np.save(save_path, data)
    print(f"Saved {data.shape} -> {save_path}")

    if not args.no_plot:
        plot_data_hist(x0, x1, MU0, SIGMA0, MU1, SIGMA1,
                       q0_low, q0_high, q1_low, q1_high,
                       FIG_DIR / 'Gaussian_mixture_data')


if __name__ == '__main__':
    main()
