"""Train NeRF on Blender Lego, evaluate held-out views, or render an orbit."""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from DataLoader import DataLoader
from HierarchicalSampler import HierarchicalSampler
from Nerf import NeRF
from PositionalEncoder import PositionalEncoder
from StratifiedSampler import StratifiedSampler
from VolumeRenderer import VolumeRenderer


def load_dataset(data_dir, split, downscale, max_images=None):
    """Keep images on CPU; transfer only sampled pixels during training."""
    loader = DataLoader(data_dir, split=split, downscale=downscale)
    frames = loader.load_images(max_images=max_images)
    images, poses = [], []
    for rgba, pose in frames.values():
        # Match the renderer's white background, including transparent pixels.
        images.append(rgba[..., :3] * rgba[..., 3:] + (1.0 - rgba[..., 3:]))
        poses.append(pose)
    images = torch.from_numpy(np.stack(images))
    poses = torch.from_numpy(np.stack(poses))
    focal = images.shape[2] / (2.0 * math.tan(loader.get_camera_angle() / 2.0))
    return images, poses, focal


def generate_rays(pixels, pose, height, width, focal):
    """Vectorized equivalent of RayGenerator; pixels are (..., 2) [u, v]."""
    u, v = pixels.unbind(dim=-1)
    camera_directions = torch.stack(
        [(u - width / 2) / focal, (height / 2 - v) / focal, -torch.ones_like(u)], dim=-1
    )
    directions = camera_directions @ pose[:3, :3].T
    return pose[:3, 3].expand_as(directions), directions


def create_models(config, device):
    kwargs = dict(position_dim=63, direction_dim=27, W=config["width"])
    return NeRF(**kwargs).to(device), NeRF(**kwargs).to(device)


def query_network(model, points, directions, point_chunk):
    """Chunk MLP queries to bound encoding/temporary memory at inference."""
    sample_count = points.shape[-2]
    points = points.reshape(-1, 3)
    # Normalize ONLY the appearance input, keeping sampling directions intact.
    view_directions = F.normalize(directions, dim=-1)
    view_directions = view_directions[:, None, :].expand(-1, sample_count, -1)
    view_directions = view_directions.reshape(-1, 3)
    predictions = []
    for start in range(0, len(points), point_chunk):
        stop = start + point_chunk
        encoded_points = PositionalEncoder.encode_tensor(points[start:stop], 10)
        encoded_directions = PositionalEncoder.encode_tensor(view_directions[start:stop], 4)
        predictions.append(model(encoded_points, encoded_directions))
    return torch.cat(predictions).reshape(-1, sample_count, 4)


def render_rays(coarse_model, fine_model, origins, directions, config,
                randomized=False, point_chunk=32768):
    """Run coarse sampling, inverse-CDF resampling, and fine compositing."""
    renderer = VolumeRenderer(white_background=True)
    coarse_t = StratifiedSampler.sample_tensor(
        directions, config["coarse_samples"], config["near"], config["far"], randomized
    )
    coarse_points = origins[:, None, :] + coarse_t[..., None] * directions[:, None, :]
    coarse_raw = query_network(coarse_model, coarse_points, directions, point_chunk)
    coarse = renderer.render(coarse_raw, coarse_t, directions)
    fine_t = HierarchicalSampler(config["fine_samples"]).sample(
        coarse_t, coarse["weights"], randomized=randomized
    )
    fine_points = origins[:, None, :] + fine_t[..., None] * directions[:, None, :]
    fine_raw = query_network(fine_model, fine_points, directions, point_chunk)
    fine = renderer.render(fine_raw, fine_t, directions)
    return coarse, fine


@torch.no_grad()
def render_image(coarse_model, fine_model, pose, height, width, focal, config,
                 ray_chunk=1024, point_chunk=32768):
    pixels = torch.arange(height * width, device=pose.device)
    colors = []
    for indices in pixels.split(ray_chunk):
        uv = torch.stack([indices % width, indices // width], dim=-1).float()
        origins, directions = generate_rays(uv, pose, height, width, focal)
        _, fine = render_rays(coarse_model, fine_model, origins, directions,
                              config, point_chunk=point_chunk)
        colors.append(fine["rgb"].cpu())
    return torch.cat(colors).reshape(height, width, 3)


def save_image(image, path):
    pixels = (image.detach().cpu().clamp(0, 1).numpy() * 255).round().astype(np.uint8)
    Image.fromarray(pixels).save(path)


def psnr(mse):
    return -10.0 * math.log10(max(float(mse), 1e-10))


ENCODING_VERSION = "nerf_raw_pow2_v1"


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["config"].get("encoding") != ENCODING_VERSION:
        raise ValueError(
            "This checkpoint uses an old or unsupported positional encoding. "
            "The corrected encoding requires new weights (63 position and 27 "
            "direction features). Start a fresh run without --resume in a new "
            "--output directory. Keep the old code to render old checkpoints."
        )
    return checkpoint


def save_checkpoint(path, coarse_model, fine_model, optimizer, step, config):
    checkpoint = {
        "coarse_model": coarse_model.state_dict(), "fine_model": fine_model.state_dict(),
        "optimizer": optimizer.state_dict(), "step": step, "config": config,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def train(args, device):
    torch.manual_seed(args.seed)
    checkpoint = load_checkpoint(args.resume) if args.resume else None
    config = checkpoint["config"] if checkpoint else {
        "encoding": ENCODING_VERSION,
        "data_dir": str(Path(args.data_dir).resolve()), "downscale": args.downscale,
        "width": args.width, "coarse_samples": args.coarse_samples,
        "fine_samples": args.fine_samples, "near": args.near, "far": args.far,
        "learning_rate": args.learning_rate, "lr_decay_steps": args.lr_decay_steps,
    }
    output = Path(args.output)
    if not args.resume and any((output / name).exists()
                               for name in ("checkpoint.pt", "metrics.jsonl")):
        raise ValueError("Output contains an existing run. Use a new --output directory "
                         "or --resume a compatible checkpoint.")
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    images, poses, focal = load_dataset(config["data_dir"], "train", config["downscale"])
    val_images, val_poses, val_focal = load_dataset(
        config["data_dir"], "val", config["downscale"], max_images=1
    )
    _, height, width, _ = images.shape
    poses = poses.to(device)
    coarse_model, fine_model = create_models(config, device)
    optimizer = torch.optim.Adam(
        list(coarse_model.parameters()) + list(fine_model.parameters()),
        lr=config["learning_rate"],
    )
    start_step = 0
    if checkpoint:
        coarse_model.load_state_dict(checkpoint["coarse_model"])
        fine_model.load_state_dict(checkpoint["fine_model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = checkpoint["step"]
        torch.set_rng_state(checkpoint["torch_rng"])
        if checkpoint["cuda_rng"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        print(f"Resuming step {start_step}; dataset/model settings come from checkpoint.")
    if start_step >= args.steps:
        raise ValueError("--steps is the total target step; it must exceed the checkpoint step.")

    print(f"Training on {device}: {height}x{width}, {args.rays} rays/step", flush=True)
    started = time.perf_counter()
    with (output / "metrics.jsonl").open("a") as metrics:
        for step in range(start_step + 1, args.steps + 1):
            coarse_model.train()
            fine_model.train()
            # Choose one random image and random pixels, like original NeRF's
            # no-batching mode. Sampling with replacement also supports tiny runs.
            image_index = torch.randint(len(images), ()).item()
            indices = torch.randint(height * width, (args.rays,))
            uv = torch.stack([indices % width, indices // width], dim=-1)
            targets = images[image_index].reshape(-1, 3)[indices].to(device)
            origins, directions = generate_rays(
                uv.to(device=device, dtype=torch.float32), poses[image_index],
                height, width, focal,
            )
            learning_rate = config["learning_rate"] * 0.1 ** (
                (step - 1) / config["lr_decay_steps"]
            )
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            optimizer.zero_grad(set_to_none=True)
            # Accumulate gradients across ray chunks to bound training memory.
            # Weight the final, possibly smaller chunk by its actual size.
            coarse_mse = fine_mse = 0.0
            for start in range(0, args.rays, args.ray_chunk):
                stop = min(start + args.ray_chunk, args.rays)
                coarse, fine = render_rays(
                    coarse_model, fine_model, origins[start:stop], directions[start:stop],
                    config, randomized=True, point_chunk=args.point_chunk,
                )
                coarse_loss = F.mse_loss(coarse["rgb"], targets[start:stop])
                fine_loss = F.mse_loss(fine["rgb"], targets[start:stop])
                fraction = (stop - start) / args.rays
                loss = (coarse_loss + fine_loss) * fraction
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at step {step}.")
                loss.backward()
                coarse_mse += coarse_loss.detach().item() * fraction
                fine_mse += fine_loss.detach().item() * fraction
            optimizer.step()

            if step == 1 or step % args.log_every == 0 or step == args.steps:
                record = {"step": step, "coarse_mse": coarse_mse, "fine_mse": fine_mse,
                          "loss": coarse_mse + fine_mse,
                          "train_psnr": psnr(fine_mse), "learning_rate": learning_rate}
                print(f"step {step:6d} | loss {coarse_mse + fine_mse:.6f} | "
                      f"train PSNR {record['train_psnr']:.2f} | "
                      f"elapsed {time.perf_counter() - started:.1f}s", flush=True)
                metrics.write(json.dumps(record) + "\n")
                metrics.flush()

            if step % args.validate_every == 0 or step == args.steps:
                coarse_model.eval()
                fine_model.eval()
                vh, vw = val_images.shape[1:3]
                prediction = render_image(
                    coarse_model, fine_model, val_poses[0].to(device), vh, vw, val_focal,
                    config, args.ray_chunk, args.point_chunk,
                )
                val_mse = F.mse_loss(prediction, val_images[0]).item()
                val_psnr = psnr(val_mse)
                save_image(prediction, output / f"validation_{step:06d}.png")
                metrics.write(json.dumps({"step": step, "val_mse": val_mse, "val_psnr": val_psnr,
                                          "validation_image": 0}) + "\n")
                metrics.flush()
                print(f"  validation view 0 PSNR: {val_psnr:.2f}", flush=True)

            if step % args.save_every == 0 or step == args.steps:
                save_checkpoint(output / "checkpoint.pt", coarse_model, fine_model,
                                optimizer, step, config)
    print(f"Saved {output / 'checkpoint.pt'}", flush=True)


def load_trained_models(path, device):
    checkpoint = load_checkpoint(path)
    config = checkpoint["config"]
    coarse_model, fine_model = create_models(config, device)
    coarse_model.load_state_dict(checkpoint["coarse_model"])
    fine_model.load_state_dict(checkpoint["fine_model"])
    coarse_model.eval()
    fine_model.eval()
    return coarse_model, fine_model, config


def orbit_pose(angle, radius, elevation, device):
    """Blender camera-to-world matrix: Z-up world, camera looks along -Z."""
    position = torch.tensor([
        radius * math.cos(elevation) * math.cos(angle),
        radius * math.cos(elevation) * math.sin(angle), radius * math.sin(elevation),
    ], device=device)
    backward = F.normalize(position, dim=0)
    right = F.normalize(torch.linalg.cross(position.new_tensor([0, 0, 1]), backward), dim=0)
    up = torch.linalg.cross(backward, right)
    pose = torch.eye(4, device=device)
    pose[:3, :3] = torch.stack([right, up, backward], dim=-1)
    pose[:3, 3] = position
    return pose


def render_orbit(args, device):
    coarse_model, fine_model, config = load_trained_models(args.checkpoint, device)
    data_dir = args.data_dir or config["data_dir"]
    downscale = args.downscale or config["downscale"]
    images, poses, focal = load_dataset(data_dir, "train", downscale, max_images=1)
    height, width = images.shape[1:3]
    radius = args.radius or float(torch.linalg.vector_norm(poses[0, :3, 3]))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    frames = []
    metadata = {"camera_angle_x": 2 * math.atan(width / (2 * focal)), "frames": []}
    for index in range(args.frames):
        pose = orbit_pose(2 * math.pi * index / args.frames, radius,
                          math.radians(args.elevation), device)
        prediction = render_image(coarse_model, fine_model, pose, height, width, focal,
                                  config, args.ray_chunk, args.point_chunk)
        name = f"frame_{index:04d}.png"
        save_image(prediction, output / name)
        metadata["frames"].append({"file_path": name,
                                    "transform_matrix": pose.cpu().tolist()})
        print(f"Rendered {index + 1}/{args.frames}: {name}", flush=True)
        if args.gif:
            with Image.open(output / name) as image:
                frames.append(image.copy())
    (output / "transforms.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if args.gif:
        frames[0].save(output / "orbit.gif", save_all=True, append_images=frames[1:],
                       duration=round(1000 / args.fps), loop=0)
        print(f"Saved {output / 'orbit.gif'}")


def save_metric_plots(output, scores, means):
    """Plot test-camera scores; the paper reports a scene average."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paper = {"psnr": 32.54, "ssim": 0.961, "lpips": 0.050}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, name in zip(axes, scores):
        ax.plot(range(len(scores[name])), scores[name], label="Per-view score")
        ax.axhline(means[name], color="C1", label="Your mean")
        ax.axhline(paper[name], color="C2", linestyle="--", label="Paper Lego mean")
        ax.set(xlabel="Test view index", ylabel=name.upper(),
               title=f"{name.upper()} ({'lower' if name == 'lpips' else 'higher'} is better)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "metrics.png", dpi=160)
    plt.close(fig)


@torch.inference_mode()
def evaluate(args, device):
    # Evaluation-only imports keep training independent of these packages.
    import lpips
    from skimage.metrics import structural_similarity

    coarse_model, fine_model, config = load_trained_models(args.checkpoint, device)
    images, poses, focal = load_dataset(
        args.data_dir or config["data_dir"], args.split,
        args.downscale or config["downscale"], args.max_images,
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    height, width = images.shape[1:3]
    if min(height, width) < 32:
        raise ValueError("SSIM/LPIPS evaluation requires images at least 32x32.")
    # LPIPS expects NCHW RGB in [-1, 1]; weights stay frozen.
    perceptual = lpips.LPIPS(net="vgg", version="0.1").to(device).eval()
    perceptual.requires_grad_(False)
    scores = {"psnr": [], "ssim": [], "lpips": []}
    rows = []
    for index, (target, pose) in enumerate(zip(images, poses)):
        prediction = render_image(coarse_model, fine_model, pose.to(device), height,
                                  width, focal, config, args.ray_chunk, args.point_chunk)
        pred_rgb = prediction.clamp(0, 1)
        score_psnr = psnr(F.mse_loss(prediction, target))
        score_ssim = float(structural_similarity(
            target.numpy(), pred_rgb.numpy(), data_range=1.0, channel_axis=-1,
            gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
        ))
        pred_tensor = pred_rgb.permute(2, 0, 1).unsqueeze(0).to(device) * 2 - 1
        target_tensor = target.permute(2, 0, 1).unsqueeze(0).to(device) * 2 - 1
        score_lpips = float(perceptual(pred_tensor, target_tensor).item())
        row = dict(view=index, psnr=score_psnr, ssim=score_ssim, lpips=score_lpips)
        rows.append(row)
        for name in scores:
            scores[name].append(row[name])
        save_image(prediction, output / f"{args.split}_{index:03d}.png")
        print(f"{args.split} view {index}: PSNR {score_psnr:.2f} | "
              f"SSIM {score_ssim:.4f} | LPIPS {score_lpips:.4f}", flush=True)
    means = {name: sum(values) / len(values) for name, values in scores.items()}
    report = {"split": args.split, "width": width, "height": height,
              "num_views": len(rows), "background": "white",
              "lpips_backbone": "vgg", "lpips_version": "0.1",
              "ssim_settings": {"gaussian_weights": True, "sigma": 1.5,
                                "use_sample_covariance": False, "data_range": 1.0},
              **{f"per_view_{name}": values for name, values in scores.items()},
              **{f"mean_{name}": value for name, value in means.items()}}
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    with (output / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["view", "psnr", "ssim", "lpips"])
        writer.writeheader()
        writer.writerows(rows)
    save_metric_plots(output, scores, means)
    print(f"Mean {args.split}: PSNR {means['psnr']:.2f} | "
          f"SSIM {means['ssim']:.4f} | LPIPS {means['lpips']:.4f}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="Train coarse and fine NeRF models")
    train_parser.add_argument("--data-dir", default="lego")
    train_parser.add_argument("--output", default="outputs/lego")
    train_parser.add_argument("--resume", type=Path)
    train_parser.add_argument("--steps", type=int, default=200000)
    train_parser.add_argument("--rays", type=int, default=1024)
    train_parser.add_argument("--downscale", type=int, default=2)
    train_parser.add_argument("--coarse-samples", type=int, default=64)
    train_parser.add_argument("--fine-samples", type=int, default=128)
    train_parser.add_argument("--width", type=int, default=256)
    train_parser.add_argument("--near", type=float, default=2.0)
    train_parser.add_argument("--far", type=float, default=6.0)
    train_parser.add_argument("--learning-rate", type=float, default=5e-4)
    train_parser.add_argument("--lr-decay-steps", type=int, default=250000)
    train_parser.add_argument("--seed", type=int, default=0)
    train_parser.add_argument("--log-every", type=int, default=100)
    train_parser.add_argument("--save-every", type=int, default=5000)
    train_parser.add_argument("--validate-every", type=int, default=5000)

    render_parser = commands.add_parser("render", help="Render a 360 degree camera orbit")
    render_parser.add_argument("--frames", type=int, default=120)
    render_parser.add_argument("--radius", type=float)
    render_parser.add_argument("--elevation", type=float, default=30.0)
    render_parser.add_argument("--gif", action="store_true")
    render_parser.add_argument("--fps", type=int, default=30)
    eval_parser = commands.add_parser("evaluate", help="Measure held-out PSNR, SSIM, and LPIPS")
    eval_parser.add_argument("--split", choices=["val", "test"], default="test")
    eval_parser.add_argument("--max-images", type=int)

    for subparser in (render_parser, eval_parser):
        subparser.add_argument("--checkpoint", type=Path, required=True)
        subparser.add_argument("--data-dir", help="Override the checkpoint's dataset path")
        subparser.add_argument("--downscale", type=int)
        subparser.add_argument("--output", default=("outputs/lego/orbit" if
                               subparser is render_parser else "outputs/lego/evaluation"))
    for subparser in (train_parser, render_parser, eval_parser):
        subparser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        subparser.add_argument("--ray-chunk", type=int, default=1024)
        subparser.add_argument("--point-chunk", type=int, default=32768)
        subparser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    positive = ["steps", "rays", "downscale", "coarse_samples", "fine_samples", "width",
                "learning_rate", "lr_decay_steps", "log_every", "save_every",
                "validate_every", "frames", "fps", "max_images", "radius",
                "ray_chunk", "point_chunk", "cpu_threads"]
    for name in positive:
        value = getattr(args, name, None)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.command == "train" and (args.coarse_samples < 3 or args.width < 2
                                    or not 0 <= args.near < args.far):
        parser.error("Require >= 3 coarse samples, width >= 2, and 0 <= near < far")
    if args.command == "render" and not -89 < args.elevation < 89:
        parser.error("--elevation must lie between -89 and 89 degrees")
    return args


def main():
    args = parse_args()
    torch.set_num_threads(args.cpu_threads)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu or a CUDA-capable environment.")
    device = torch.device(device_name)
    if device.type == "cpu" and args.command == "train":
        print("CUDA unavailable or CPU selected. Full NeRF training is slow on CPU.", flush=True)
    {"train": train, "render": render_orbit, "evaluate": evaluate}[args.command](args, device)


if __name__ == "__main__":
    main()
