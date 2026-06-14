import datetime
import json
import os
import random
import warnings

import numpy as np
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset import dataset_TM_eval, dataset_VQ
from models.PartVAE import HumanPartVAE
from models.evaluator_wrapper import EvaluatorModelWrapper
from options import option_part_vae
from options.get_eval_option import get_opt
import utils.losses as losses
import utils.utils_model as utils_model
from utils.word_vectorizer import WordVectorizer

warnings.filterwarnings("ignore")


def update_lr_warm_up(optimizer, nb_iter, warm_up_iter, lr):
    current_lr = lr * (nb_iter + 1) / (warm_up_iter + 1)
    for param_group in optimizer.param_groups:
        param_group["lr"] = current_lr
    return optimizer, current_lr


def kl_weight_at(args, nb_iter):
    if args.kl_anneal_iter <= 0:
        return args.kl_weight
    return args.kl_weight * min(1.0, float(nb_iter) / float(args.kl_anneal_iter))


def init_partvae_save_folder(args):
    if args.resume_state:
        args.resume_state = os.path.abspath(args.resume_state)
        args.out_dir = os.path.dirname(args.resume_state)
        os.makedirs(args.out_dir, exist_ok=True)
        return

    args.out_dir = os.path.join(args.out_dir, "partvae")
    if args.exp_name != "TEMP":
        date = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        args.out_dir = f"./{args.out_dir}/{date}_{args.exp_name}/"
    else:
        args.out_dir = os.path.join(args.out_dir, args.exp_name)
    os.makedirs(args.out_dir, exist_ok=False)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_eval(args):
    w_vectorizer = WordVectorizer("./glove", "our_vab")
    if args.dataname == "kit":
        dataset_opt_path = "checkpoints/kit/Comp_v6_KLD005/opt.txt"
        args.nb_joints = 21
    else:
        dataset_opt_path = "checkpoints/t2m/Comp_v6_KLD005/opt.txt"
        args.nb_joints = 22
    wrapper_opt = get_opt(dataset_opt_path, torch.device("cuda"))
    eval_wrapper = EvaluatorModelWrapper(wrapper_opt)
    val_loader = dataset_TM_eval.DATALoader(
        args.dataname,
        False,
        32,
        w_vectorizer,
        unit_length=2 ** args.down_t,
    )
    return val_loader, eval_wrapper


def load_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def build_model(args):
    net = HumanPartVAE(
        args,
        latent_dim=args.latent_dim,
        encoder_emb_width=args.encoder_emb_width,
        down_t=args.down_t,
        stride_t=args.stride_t,
        width=args.width,
        depth=args.depth,
        dilation_growth_rate=args.dilation_growth_rate,
        activation=args.vae_act,
        norm=args.vae_norm,
        kl_reduction=args.kl_reduction,
    )
    if args.resume_pth:
        ckpt = load_checkpoint(args.resume_pth)
        state = ckpt["net"] if isinstance(ckpt, dict) and "net" in ckpt else ckpt
        net.load_state_dict(state, strict=True)
    return net


def default_best_state():
    return {
        "fid": 1000.0,
        "iter": 0,
        "div": 100.0,
        "top1": 0.0,
        "top2": 0.0,
        "top3": 0.0,
        "matching": 100.0,
    }


def optimizer_to_device(optimizer, device):
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def save_training_state(args, net, optimizer, scheduler, global_iter, train_iter, best_state, logger, tag="latest"):
    payload = {
        "net": net.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "global_iter": int(global_iter),
        "train_iter": int(train_iter),
        "best": dict(best_state),
        "args": vars(args),
        "rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
    }
    latest_path = os.path.join(args.out_dir, "train_state_latest.pth")
    torch.save(payload, latest_path)
    torch.save({"net": net.state_dict()}, os.path.join(args.out_dir, "net_last.pth"))
    if args.keep_iter_checkpoints and tag != "latest":
        snapshot_path = os.path.join(args.out_dir, f"train_state_iter_{int(global_iter):07d}.pth")
        torch.save(payload, snapshot_path)
    logger.info(f"Checkpoint. Iter {int(global_iter)} : saved training state ({tag}) to {latest_path}")


def load_training_state(args, net, optimizer, scheduler, logger):
    if not args.resume_state:
        return 0, 0, default_best_state()

    ckpt = load_checkpoint(args.resume_state)
    net.load_state_dict(ckpt["net"], strict=True)
    optimizer.load_state_dict(ckpt["optimizer"])
    optimizer_to_device(optimizer, next(net.parameters()).device)
    scheduler.load_state_dict(ckpt["scheduler"])

    if "rng_state" in ckpt and ckpt["rng_state"] is not None:
        torch.set_rng_state(ckpt["rng_state"])
    if torch.cuda.is_available() and ckpt.get("cuda_rng_state") is not None:
        torch.cuda.set_rng_state_all(ckpt["cuda_rng_state"])
    if "numpy_rng_state" in ckpt and ckpt["numpy_rng_state"] is not None:
        np.random.set_state(ckpt["numpy_rng_state"])
    if "python_rng_state" in ckpt and ckpt["python_rng_state"] is not None:
        random.setstate(ckpt["python_rng_state"])

    best_state = default_best_state()
    best_state.update(ckpt.get("best", {}))
    global_iter = int(ckpt.get("global_iter", 0))
    train_iter = int(ckpt.get("train_iter", max(0, global_iter - args.warm_up_iter)))
    logger.info(f"Resumed full PartVAE training state from {args.resume_state} at global_iter={global_iter}, train_iter={train_iter}")
    return global_iter, train_iter, best_state


def train_step(args, net, loss_fn, gt_motion, nb_iter):
    pred_motion, kl_loss, latent_std = net(gt_motion)
    loss_motion = loss_fn(pred_motion, gt_motion)
    loss_vel = loss_fn.forward_joint(pred_motion, gt_motion)
    kl_w = kl_weight_at(args, nb_iter)
    loss = loss_motion + kl_w * kl_loss + args.loss_vel * loss_vel
    return loss, loss_motion, loss_vel, kl_loss, latent_std, kl_w


def main():
    args = option_part_vae.get_args_parser()
    if args.resume_state and args.resume_pth:
        raise ValueError("--resume-state and --resume-pth are mutually exclusive; use --resume-state for full continuation")

    set_seed(args.seed)
    init_partvae_save_folder(args)

    logger = utils_model.get_logger(args.out_dir)
    writer = SummaryWriter(args.out_dir)
    logger.info(json.dumps(vars(args), indent=4, sort_keys=True))

    if args.dataname == "kit":
        args.nb_joints = 21
    else:
        args.nb_joints = 22
    logger.info(f"Training PartVAE on {args.dataname}, motions are with {args.nb_joints} joints")

    train_loader = dataset_VQ.DATALoader(
        args.dataname,
        args.batch_size,
        window_size=args.window_size,
        unit_length=2 ** args.down_t,
    )
    train_loader_iter = dataset_VQ.cycle(train_loader)

    eval_trans = None
    val_loader, eval_wrapper = (None, None)
    if not args.no_eval:
        from utils import eval_trans as eval_trans_module

        eval_trans = eval_trans_module
        val_loader, eval_wrapper = build_eval(args)

    net = build_model(args).cuda().train()
    optimizer = optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.lr_scheduler, gamma=args.gamma)
    loss_fn = losses.ReConsLoss(args.recons_loss, args.nb_joints)
    resume_global_iter, resume_train_iter, best_state = load_training_state(args, net, optimizer, scheduler, logger)

    avg_recons, avg_kl, avg_latent_std = 0.0, 0.0, 0.0
    last_global_iter = resume_global_iter
    if resume_global_iter < args.warm_up_iter:
        warmup_start_iter = max(1, resume_global_iter + 1)
        for nb_iter in tqdm(range(warmup_start_iter, args.warm_up_iter)):
            optimizer, current_lr = update_lr_warm_up(optimizer, nb_iter, args.warm_up_iter, args.lr)
            gt_motion = next(train_loader_iter).cuda().float()
            loss, loss_motion, _, kl_loss, latent_std, kl_w = train_step(args, net, loss_fn, gt_motion, nb_iter)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            last_global_iter = nb_iter

            avg_recons += loss_motion.item()
            avg_kl += kl_loss.item()
            avg_latent_std += latent_std.item()
            if nb_iter % args.print_iter == 0:
                avg_recons /= args.print_iter
                avg_kl /= args.print_iter
                avg_latent_std /= args.print_iter
                logger.info(
                    f"Warmup. Iter {nb_iter} :  lr {current_lr:.5f} \t KL. {avg_kl:.5f} "
                    f"\t KLw. {kl_w:.6f} \t LatStd. {avg_latent_std:.3f} \t Recons.  {avg_recons:.5f}"
                )
                avg_recons, avg_kl, avg_latent_std = 0.0, 0.0, 0.0

            if args.save_iter > 0 and nb_iter % args.save_iter == 0:
                save_training_state(args, net, optimizer, scheduler, nb_iter, 0, best_state, logger, tag=f"warmup_{nb_iter}")
    else:
        logger.info(f"Skipping warmup; resume state is already at global_iter={resume_global_iter}")

    if not args.no_eval and resume_train_iter == 0 and resume_global_iter < args.warm_up_iter:
        best_state["fid"], best_state["iter"], best_state["div"], best_state["top1"], best_state["top2"], best_state["top3"], best_state["matching"], writer, logger = eval_trans.evaluation_vqvae(
            args.out_dir,
            val_loader,
            net,
            logger,
            writer,
            args.warm_up_iter,
            best_fid=best_state["fid"],
            best_iter=best_state["iter"],
            best_div=best_state["div"],
            best_top1=best_state["top1"],
            best_top2=best_state["top2"],
            best_top3=best_state["top3"],
            best_matching=best_state["matching"],
            eval_wrapper=eval_wrapper,
        )
        last_global_iter = args.warm_up_iter
        save_training_state(args, net, optimizer, scheduler, args.warm_up_iter, 0, best_state, logger, tag="post_warmup")

    avg_recons, avg_kl, avg_latent_std = 0.0, 0.0, 0.0
    start_train_iter = resume_train_iter + 1
    if start_train_iter > args.total_iter:
        logger.info(f"Resume state already reached train_iter={resume_train_iter}; requested total_iter={args.total_iter}")
    for nb_iter in tqdm(range(start_train_iter, args.total_iter + 1)):
        gt_motion = next(train_loader_iter).cuda().float()
        global_iter = args.warm_up_iter + nb_iter
        loss, loss_motion, _, kl_loss, latent_std, kl_w = train_step(args, net, loss_fn, gt_motion, global_iter)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        last_global_iter = global_iter

        avg_recons += loss_motion.item()
        avg_kl += kl_loss.item()
        avg_latent_std += latent_std.item()

        if nb_iter % args.print_iter == 0:
            avg_recons /= args.print_iter
            avg_kl /= args.print_iter
            avg_latent_std /= args.print_iter
            writer.add_scalar("./Train/L1", avg_recons, global_iter)
            writer.add_scalar("./Train/KL", avg_kl, global_iter)
            writer.add_scalar("./Train/KL_weight", kl_w, global_iter)
            writer.add_scalar("./Train/LatStd", avg_latent_std, global_iter)
            logger.info(
                f"Train. Iter {global_iter} : \t KL. {avg_kl:.5f} \t KLw. {kl_w:.6f} "
                f"\t LatStd. {avg_latent_std:.3f} \t Recons.  {avg_recons:.5f}"
            )
            avg_recons, avg_kl, avg_latent_std = 0.0, 0.0, 0.0

        if not args.no_eval and nb_iter % args.eval_iter == 0:
            best_state["fid"], best_state["iter"], best_state["div"], best_state["top1"], best_state["top2"], best_state["top3"], best_state["matching"], writer, logger = eval_trans.evaluation_vqvae(
                args.out_dir,
                val_loader,
                net,
                logger,
                writer,
                global_iter,
                best_state["fid"],
                best_state["iter"],
                best_state["div"],
                best_state["top1"],
                best_state["top2"],
                best_state["top3"],
                best_state["matching"],
                eval_wrapper=eval_wrapper,
            )

        if args.save_iter > 0 and nb_iter % args.save_iter == 0:
            save_training_state(args, net, optimizer, scheduler, global_iter, nb_iter, best_state, logger, tag=f"iter_{global_iter}")

    final_train_iter = max(0, min(args.total_iter, last_global_iter - args.warm_up_iter))
    save_training_state(args, net, optimizer, scheduler, last_global_iter, final_train_iter, best_state, logger, tag="final")
    writer.close()


if __name__ == "__main__":
    main()
