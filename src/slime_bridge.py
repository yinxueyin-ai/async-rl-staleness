"""Import slime's own loss and async worker on a machine without Megatron, SGLang or a GPU.

Only `megatron.core.mpu` (single-process answers) and the optional `sglang_router`
package are stubbed. Everything that decides the gradient is slime's unmodified code.
"""
import importlib
import os
import sys
import types
from argparse import Namespace

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
SLIME = os.environ.get("SLIME_PATH", os.path.expanduser("~/w/slime"))


def _stub():
    if "megatron.core" in sys.modules:
        return
    mpu = types.ModuleType("megatron.core.mpu")
    mpu.get_tensor_model_parallel_group = lambda: None
    mpu.get_context_parallel_world_size = lambda: 1
    mpu.get_tensor_model_parallel_world_size = lambda: 1
    mpu.get_context_parallel_rank = lambda: 0
    mpu.is_pipeline_last_stage = lambda: True
    megatron, core = types.ModuleType("megatron"), types.ModuleType("megatron.core")
    megatron.core, core.mpu = core, mpu
    sys.modules.update({"megatron": megatron, "megatron.core": core, "megatron.core.mpu": mpu})
    router = types.ModuleType("sglang_router")
    router.__version__ = "0.2.3"
    sys.modules.setdefault("sglang_router", router)
    sys.path.insert(0, SLIME)
    importlib.import_module("slime.backends")
    # Skip the package __init__, which pulls in the full Megatron trainer.
    package = types.ModuleType("slime.backends.megatron_utils")
    package.__path__ = [os.path.join(SLIME, "slime/backends/megatron_utils")]
    sys.modules["slime.backends.megatron_utils"] = package


def load_loss():
    _stub()
    return importlib.import_module("slime.backends.megatron_utils.loss")


def load_worker():
    _stub()
    return importlib.import_module("slime.rollout.fully_async_rollout")


CORRECTIONS = {
    # slime's default: old log-probs are recomputed by the trainer, so stale data is used as if fresh
    "none": {},
    # --use-rollout-logprobs: PPO clip against the log-probs of the policy that generated the tokens
    "ppo": dict(use_rollout_logprobs=True),
    # --use-tis
    "tis": dict(use_tis=True),
    # --use-tis --custom-tis-function-path ...icepop_function
    "icepop": dict(
        use_tis=True,
        tis_clip_low=0.5,
        tis_clip=2.0,
        custom_tis_function_path="slime.backends.megatron_utils.loss.icepop_function",
    ),
}


def loss_args(correction="none"):
    values = dict(
        rollout_data_transport="object-store", pg_loss_type=None, use_score_centering=False,
        use_tis=False, tis_clip_low=0.0, tis_clip=2.0, custom_tis_function_path=None,
        rollout_temperature=1.0, rollout_top_p=1.0, rollout_top_k=-1, allgather_cp=False,
        log_probs_chunk_size=-1, entropy_coef=0.0, use_kl_loss=False, use_rollout_logprobs=False,
        loss_type="policy_loss", advantage_estimator="grpo", opd_full_vocab=False,
        opd_teacher_top_k=0, use_opsm=False, eps_clip=0.2, eps_clip_high=0.2, eps_clip_c=None,
        get_mismatch_metrics=False, custom_pg_loss_reducer_function_path=None,
        calculate_per_token_loss=False, use_unbiased_kl=False,
    )
    return Namespace(**(values | CORRECTIONS[correction]))
