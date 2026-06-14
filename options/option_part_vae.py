import argparse


def get_args_parser():
    parser = argparse.ArgumentParser(
        description="Part-aware continuous VAE training",
        add_help=True,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--dataname", type=str, default="t2m", choices=["t2m", "kit"])
    parser.add_argument("--batch-size", default=256, type=int)
    parser.add_argument("--window-size", type=int, default=64)

    parser.add_argument("--total-iter", default=300000, type=int)
    parser.add_argument("--warm-up-iter", default=1000, type=int)
    parser.add_argument("--lr", default=2e-4, type=float)
    parser.add_argument("--lr-scheduler", default=[200000], nargs="+", type=int)
    parser.add_argument("--gamma", default=0.05, type=float)
    parser.add_argument("--weight-decay", default=0.0, type=float)

    parser.add_argument("--kl-weight", type=float, default=0.005)
    parser.add_argument("--kl-anneal-iter", type=int, default=10000)
    parser.add_argument("--kl-reduction", type=str, default="sum", choices=["sum", "mean"])
    parser.add_argument("--loss-vel", type=float, default=0.5)
    parser.add_argument("--recons-loss", type=str, default="l1_smooth", choices=["l1", "l2", "l1_smooth"])

    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--encoder-emb-width", type=int, default=128)
    parser.add_argument("--down-t", type=int, default=2)
    parser.add_argument("--stride-t", type=int, default=2)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--dilation-growth-rate", type=int, default=3)
    parser.add_argument("--vae-act", type=str, default="relu", choices=["relu", "silu", "gelu"])
    parser.add_argument("--vae-norm", type=str, default=None)

    parser.add_argument("--resume-pth", type=str, default=None, help="network-only warm start checkpoint")
    parser.add_argument("--resume-state", type=str, default=None, help="full training-state checkpoint; resumes in that run directory")
    parser.add_argument("--partition-file", type=str, default=None)

    parser.add_argument("--out-dir", type=str, default="output")
    parser.add_argument("--results-dir", type=str, default="visual_results/")
    parser.add_argument("--visual-name", type=str, default="partvae")
    parser.add_argument("--exp-name", type=str, default="partvae_debug")
    parser.add_argument("--print-iter", default=200, type=int)
    parser.add_argument("--eval-iter", default=5000, type=int)
    parser.add_argument("--save-iter", default=5000, type=int, help="training-state/net_last checkpoint interval")
    parser.add_argument("--keep-iter-checkpoints", action="store_true", help="also keep train_state_iter_*.pth snapshots instead of only latest")
    parser.add_argument("--seed", default=123, type=int)
    parser.add_argument("--nb-vis", default=20, type=int)
    parser.add_argument("--vis-gt", action="store_true")
    parser.add_argument("--no-eval", action="store_true")

    return parser.parse_args()
