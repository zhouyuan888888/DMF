import argparse
import os
import random
import statistics
import time

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from models.dmf import DMF
from utils.common import load_config

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'true')


def load_dmf(config_path,
             ckpt_path,
             overrides=(),
             device='cuda'):
    model = DMF(load_config(config_path, list(overrides)))
    ckpt = torch.load(ckpt_path,
                      map_location='cpu',
                      weights_only=False)
    model.on_load_checkpoint(ckpt)
    model.load_state_dict(ckpt['state_dict'])
    return model.to(device).eval()


def text_adapter(model,
                 clip_features):
    """Trainable part of the text encoder, applied to the [B, 77, d_text] output of the CLIP backbone."""
    te = model.text_encoder
    return te.adapter_norm(te.adapter(clip_features))[:, 0]


@torch.no_grad()
def measure_efficiency(model,
                       frames,
                       batch,
                       warmup,
                       iters):
    device = model.device
    d_text = model.text_encoder.adapter_norm.normalized_shape[0]
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model.requires_grad_(False)          # FlopCounterMode rejects inputs that are views of trainable weights
    steps = model.encode_motion(
        torch.randn(1,
                    frames,
                    model.vae.cfg.vae.d_input,
                    device=device)).shape[1]

    def inputs(n):
        actor = torch.randn(n, steps, model.d_model, device=device)        # actor latents (VAE excluded)
        clip_features = torch.randn(n, 77, d_text, device=device)          # CLIP backbone output (excluded)
        return actor, clip_features

    def generate(actor,
                 clip_features):
        return model.generate_latents(actor,
                                      text_adapter(model, clip_features))

    # The fused fast path of nn.TransformerEncoder (the text adapter) is invisible to the FLOP counter.
    torch.backends.mha.set_fastpath_enabled(False)
    with FlopCounterMode(display=False) as counter:
        generate(*inputs(1))
    torch.backends.mha.set_fastpath_enabled(True)
    gflops = counter.get_total_flops() / 1e9 / frames * 100

    actor, clip_features = inputs(batch)
    for _ in range(warmup):
        generate(actor, clip_features)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(iters):
        start.record()
        generate(actor, clip_features)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    ms = statistics.mean(times) / (batch * frames) * 100

    print(f'{params / 1e6:.2f}M params | {steps} AR steps for {frames} frames | '
          f'{gflops:.2f} GFLOPs / 100 frames | {ms:.2f} ms / 100 frames '
          f'(batch {batch}: {statistics.mean(times):.1f} +/- {statistics.stdev(times):.1f} ms over {iters} runs, '
          f'{torch.cuda.get_device_name()})')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',
                        required=True,
                        help='config the checkpoint was trained with')
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--reps',
                        type=int,
                        default=20,
                        help='replications of the evaluation')
    parser.add_argument('--no-mm',
                        action='store_true',
                        help='skip MultiModality (faster)')
    parser.add_argument('--seed', type=int, default=None)
    eff = parser.add_argument_group('efficiency (with --efficiency)')
    eff.add_argument('--efficiency', action='store_true',
                     help='report parameters, GFLOPs and runtime instead of the generation metrics')
    eff.add_argument('--frames',
                     type=int,
                     default=150,
                     help='motion frames per sequence')
    eff.add_argument('--batch', type=int, default=256)
    eff.add_argument('--warmup', type=int, default=10)
    eff.add_argument('--iters', type=int, default=300)
    args, overrides = parser.parse_known_args()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    model = load_dmf(args.config, args.ckpt, overrides)
    print(f'Loaded {args.ckpt} ({model.dataset}, {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f}M trainable params)')

    if args.efficiency:
        measure_efficiency(model,
                           args.frames,
                           args.batch,
                           args.warmup,
                           args.iters)
        return

    start = time.time()
    result = model.build_evaluator(is_mm=not args.no_mm).evaluation(replication_times=args.reps)
    print(f'\nEvaluation took {(time.time() - start) / 60:.1f} min ({args.reps} replications)')
    for k, v in result.items():
        if not k.endswith('_conf'):
            conf = result.get(f'{k}_conf')
            print(f'{k}: {v}' + (f' +/- {conf}' if conf is not None else ''))


if __name__ == '__main__':
    main()
