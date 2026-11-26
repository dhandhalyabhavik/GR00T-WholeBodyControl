"""Run a released SONIC PyTorch checkpoint without Isaac Lab and check it against its ONNX export.

The script builds the SONIC actor (``UniversalTokenModule``) from ``config.yaml`` and
``last.pt``, runs every encoder and the ``g1_dyn`` decoder on a PyTorch device (Intel XPU,
then CUDA, then the CPU, unless ``--device`` is given), and compares the result with the
released ``model_encoder.onnx`` and ``model_decoder.onnx`` on the same random inputs (ONNX
Runtime on the CPU, fp32). It exits with status 1 when the outputs do not match.

Example (default release)::

    python download_from_hf.py --training --no-smpl
    python download_from_hf.py --no-planner
    python gear_sonic/scripts/verify_torch_policy.py --variant sonic_release
"""

import argparse
import io
import os
import pickle
import sys
import types

import numpy as np
import omegaconf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from gear_sonic.trl.utils import common as trl_common  # noqa: E402

NUM_ACTIONS = 29
# Checkpoint and ONNX prefix of each release, as placed by download_from_hf.py.
VARIANTS = {
    "sonic_release": ("sonic_release/last.pt", "gear_sonic_deploy/policy/release/model"),
    "low_latency": ("low_latency/last.pt", "gear_sonic_deploy/policy/low_latency/model"),
    "sonic_v1_1": ("sonic_v1_1/last.pt", "gear_sonic_deploy/policy/sonic_v1_1/model"),
}
# Pass criteria against ONNX. Encoder tokens are quantized, so an input within float rounding
# of a quantization boundary can round to the neighbouring level on another backend.
MIN_TOKEN_MATCH = 0.999
MAX_ACTION_DIFF = 1e-3
# 10 frames of (base angular velocity 3, joint positions 29, joint velocities 29, last actions 29,
# gravity direction 3)
ACTOR_OBS_DIM = 930


def get_default_device():
    """Return Intel XPU when available, then CUDA, then the CPU."""
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_train_config(checkpoint):
    """Load the ``config.yaml`` next to a checkpoint, with the module path rewrites of eval."""
    with open(os.path.join(os.path.dirname(checkpoint), "config.yaml")) as f:
        raw = f.read()
    raw = raw.replace("groot.rl.trl.", "gear_sonic.trl.")
    raw = raw.replace("groot.rl.envs.", "gear_sonic.envs.")
    raw = raw.replace("groot.rl.utils.", "gear_sonic.utils.")
    raw = raw.replace("groot.rl.agents.modules.modules.", "gear_sonic.trl.modules.base_module.")
    raw = raw.replace("groot.rl.agents.", "gear_sonic.trl.")
    return omegaconf.OmegaConf.load(io.StringIO(raw))


def tokenizer_layout(cfg, include_root_height=False):
    """Tokenizer observation terms in the order of the deployed encoder input, with shapes.

    The deployed encoder input is ``[encoder_id | tokenizer terms]``. Only the terms read by the
    encoders are kept; the default release also carries the two root height terms.
    """
    motion = cfg.manager_env.commands.motion
    nf = int(motion.num_future_frames)
    snf = int(motion.smpl_num_future_frames)
    encoders = cfg.algo.config.actor.backbone.encoders
    shapes = {
        "encoder_index": (len(encoders),),
        "command_multi_future_nonflat": (nf, 2 * NUM_ACTIONS),
        "command_z_multi_future_nonflat": (nf, 1),
        "command_z": (1,),
        "motion_anchor_ori_b": (6,),
        "motion_anchor_ori_b_mf_nonflat": (nf, 6),
        "motion_anchor_ori_heading_mf_nonflat": (nf, 6),
        "motion_anchor_ori_heading": (6,),
        "command_multi_future_lower_body": (nf * 24,),
        "vr_3point_local_target": (9,),
        "vr_3point_local_orn_target": (12,),
        "smpl_joints_multi_future_local_nonflat": (snf, 72),
        "smpl_root_ori_b_multi_future": (snf, 6),
        "smpl_root_ori_heading_multi_future": (snf, 6),
        "joint_pos_multi_future_wrist_for_smpl": (snf, 6),
    }
    used = {"encoder_index"}
    for encoder in encoders.values():
        used.update(encoder.inputs)
    if include_root_height:
        used.update(["command_z_multi_future_nonflat", "command_z"])
    unknown = used - set(shapes)
    if unknown:
        raise ValueError(f"Unknown tokenizer observations: {sorted(unknown)}")
    return [(name, shape) for name, shape in shapes.items() if name in used]


def build_actor(cfg, layout):
    """Instantiate the actor from the training config, without an Isaac Lab environment."""
    env_config = omegaconf.OmegaConf.create(
        {
            "obs": {
                "group_obs_dims": {"tokenizer": {n: list(s) for n, s in layout}},
                "group_obs_names": {"tokenizer": [n for n, _ in layout]},
            },
            "robot": {
                "actions_dim": NUM_ACTIONS,
                "algo_obs_dim_dict": {"actor_obs": ACTOR_OBS_DIM},
            },
        }
    )
    actor_cfg = omegaconf.OmegaConf.to_container(cfg.algo.config.actor, resolve=True)
    # Auxiliary losses are only used in training and hold no weights.
    actor_cfg["backbone"]["aux_loss_func"] = {}
    actor_cfg["backbone"]["aux_loss_coef"] = {}
    return trl_common.custom_instantiate(
        omegaconf.OmegaConf.create(actor_cfg),
        env_config=env_config,
        algo_config=cfg.algo.config,
        module_dim_dict={},
        _resolve=False,
    )


class _Placeholder:
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


class _PolicyUnpickler(pickle.Unpickler):
    """Replaces trainer objects (trl, transformers) that are not needed to run the policy."""

    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (ModuleNotFoundError, AttributeError):
            return type(name, (_Placeholder,), {"__module__": module})


def load_policy_state_dict(checkpoint):
    """Load the policy weights of a training checkpoint on the CPU."""
    pickle_module = types.SimpleNamespace(
        Unpickler=_PolicyUnpickler, load=pickle.load, __name__="pickle"
    )
    ckpt = torch.load(
        checkpoint, map_location="cpu", weights_only=False, pickle_module=pickle_module
    )
    if "actor_model_state_dict" in ckpt:
        return ckpt["actor_model_state_dict"]
    return ckpt["policy_state_dict"]


def encode(module, layout, inputs):
    """Same computation as the encoders-only ONNX export in ``utils/inference_helpers.py``."""
    encoder_names = module.encoders_to_iterate
    index = inputs[:, 0].long()
    onehot = torch.zeros(inputs.shape[0], len(encoder_names), device=inputs.device)
    onehot[torch.arange(inputs.shape[0], device=inputs.device), index] = 1.0
    tokenizer_input = inputs[:, 1:].unsqueeze(1)
    tokenizer_obs, start = {}, 0
    for name, shape in layout:
        size = int(np.prod(shape))
        data = tokenizer_input[..., start : start + size]
        tokenizer_obs[name] = data.reshape(data.shape[:2] + tuple(shape))
        start += size
    tokens = []
    for encoder_name in encoder_names:
        features = {k: tokenizer_obs[k] for k in module.encoder_input_features[encoder_name]}
        tokens.append(module.encode(encoder_name, features)[0])
    tokens = torch.stack(tokens, dim=0)
    weights = onehot.t()
    while weights.ndim < tokens.ndim:
        weights = weights.unsqueeze(-1)
    return (tokens * weights).sum(dim=0).flatten(start_dim=-2)


def decode(module, inputs, decoder_name="g1_dyn"):
    """Same computation as the decoder-only ONNX export: ``[token | proprioception]`` to action."""
    token_dim = module.token_total_dim
    decode_input = {
        "token_flattened": inputs[:, None, :token_dim],
        "proprioception": inputs[:, None, token_dim:],
    }
    return module.decode(decoder_name, decode_input)["action"].squeeze(1)


def run_onnx(path, inputs):
    import onnxruntime as ort

    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    outputs = [session.run(None, {name: inputs[i : i + 1]})[0] for i in range(len(inputs))]
    return np.concatenate(outputs, axis=0)


def onnx_input_width(path):
    import onnxruntime as ort

    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return session.get_inputs()[0].shape[-1]


def compare(name, value, reference):
    diff = np.abs(value.astype(np.float64) - reference.astype(np.float64))
    a = value.reshape(len(value), -1).astype(np.float64)
    b = reference.reshape(len(reference), -1).astype(np.float64)
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    print(
        f"{name:<36} max abs diff {diff.max():.3e}  mean abs diff {diff.mean():.3e}  "
        f"min cosine {cos.min():.6f}"
    )
    return diff.max()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="sonic_release")
    parser.add_argument("--checkpoint", help="last.pt with config.yaml next to it")
    parser.add_argument(
        "--onnx-prefix",
        help="prefix of the deployed files, e.g. gear_sonic_deploy/policy/release/model",
    )
    parser.add_argument(
        "--device", default=None, help="xpu, cuda or cpu (default: xpu, then cuda, then cpu)"
    )
    parser.add_argument("--num-samples", type=int, default=64, help="samples per encoder")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    checkpoint = args.checkpoint or VARIANTS[args.variant][0]
    onnx_prefix = args.onnx_prefix or VARIANTS[args.variant][1]
    device = torch.device(args.device) if args.device else get_default_device()
    encoder_onnx = onnx_prefix + "_encoder.onnx"
    decoder_onnx = onnx_prefix + "_decoder.onnx"

    cfg = load_train_config(checkpoint)
    width = onnx_input_width(encoder_onnx)
    layout = None
    for include_root_height in (False, True):
        candidate = tokenizer_layout(cfg, include_root_height)
        if 1 + sum(int(np.prod(s)) for _, s in candidate) == width:
            layout = candidate
    if layout is None:
        raise ValueError(f"No tokenizer layout matches the encoder input width {width}")

    actor = build_actor(cfg, layout)
    actor.load_state_dict(load_policy_state_dict(checkpoint))
    actor.eval()
    module = actor.actor_module.to(device)
    print(f"Policy on {next(module.parameters()).device}, torch {torch.__version__}")

    # Same inputs for every backend, drawn once on the CPU.
    generator = torch.Generator().manual_seed(args.seed)
    num_encoders = len(module.encoders_to_iterate)
    encoder_inputs = torch.cat(
        [
            torch.cat(
                [
                    torch.full((args.num_samples, 1), float(i)),
                    torch.randn(args.num_samples, width - 1, generator=generator),
                ],
                dim=1,
            )
            for i in range(num_encoders)
        ]
    )
    proprioception = torch.randn(len(encoder_inputs), ACTOR_OBS_DIM, generator=generator)

    onnx_tokens = run_onnx(encoder_onnx, encoder_inputs.numpy())
    decoder_inputs = torch.cat([torch.from_numpy(onnx_tokens), proprioception], dim=1)
    onnx_actions = run_onnx(decoder_onnx, decoder_inputs.numpy())

    with torch.inference_mode():
        tokens = encode(module, layout, encoder_inputs.to(device)).cpu().numpy()
        actions = decode(module, decoder_inputs.to(device)).cpu().numpy()
        own_inputs = torch.cat([torch.from_numpy(tokens), proprioception], dim=1).to(device)
        end_to_end = decode(module, own_inputs).cpu().numpy()

    token_match = float((tokens == onnx_tokens).mean())
    print(f"Encoder tokens equal to ONNX: {100.0 * token_match:.2f}%")
    compare("encoder tokens vs ONNX", tokens, onnx_tokens)
    action_diff = compare("decoder action vs ONNX", actions, onnx_actions)
    compare("encoder + decoder action vs ONNX", end_to_end, onnx_actions)

    failures = []
    if not token_match >= MIN_TOKEN_MATCH:
        failures.append(f"tokens equal {100.0 * token_match:.2f}% < {100.0 * MIN_TOKEN_MATCH}%")
    if not action_diff <= MAX_ACTION_DIFF:
        failures.append(f"decoder action max abs diff {action_diff:.3e} > {MAX_ACTION_DIFF}")
    if failures:
        print("FAILED: " + "; ".join(failures))
        sys.exit(1)
    print(f"PASSED on {device.type}")


if __name__ == "__main__":
    main()
