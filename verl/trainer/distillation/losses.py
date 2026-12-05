# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch
from tensordict import TensorDict

from verl.base_config import BaseConfig
from verl.trainer.ppo.core_algos import agg_loss, get_policy_loss_fn, kl_penalty
from verl.utils.metric import AggregationType, Metric
from verl.workers.config import ActorConfig, DistillationConfig, DistillationLossConfig
from verl.workers.utils.losses import ppo_loss
from verl.workers.utils.padding import no_padding_2_padding

DistillationLossFn = Callable[
    [
        ActorConfig,  # actor_config
        DistillationConfig,  # distillation_config
        dict,  # model_output
        TensorDict,  # micro batch input
    ],
    tuple[torch.Tensor, dict[str, Any]],
]


def is_distillation_enabled(config: Optional[DistillationConfig]) -> bool:
    """Check if distillation is enabled based on the provided configuration."""
    if config is None:
        return False
    return config.enabled


@dataclass
class DistillationLossSettings(BaseConfig):
    """
    Settings for a distillation loss function to be registered.

    Args:
        names (str | list[str]): Name(s) to register the distillation loss function under.
        use_topk (bool): Whether the loss function uses top-k log probabilities.
        use_estimator (bool): Whether the loss function uses single-sample KL estimators.
    """

    names: str | list[str] = field(default_factory=list)
    use_topk: bool = False
    use_estimator: bool = False
    # rl-distill fork: the teacher is evaluated by an extra frozen forward pass inside the actor update (on the
    # student's own top-k support) instead of a separate vLLM teacher server. No teacher rollout workers are created.
    teacher_in_actor: bool = False

    _mutable_fields = {"names"}

    def __post_init__(self):
        self.names = [self.names] if isinstance(self.names, str) else self.names
        if sum([self.use_topk, self.use_estimator]) != 1:
            raise ValueError(
                f"Expected only one of use_estimator, use_topk, but got {self.use_estimator=}, {self.use_topk=}."
            )


DISTILLATION_LOSS_REGISTRY: dict[str, DistillationLossFn] = {}
DISTILLATION_SETTINGS_REGISTRY: dict[str, DistillationLossSettings] = {}


def register_distillation_loss(
    loss_settings: DistillationLossSettings,
) -> Callable[[DistillationLossFn], DistillationLossFn]:
    """Register a distillation loss function with the given name."""

    def decorator(func: DistillationLossFn) -> DistillationLossFn:
        for name in loss_settings.names:
            if name in DISTILLATION_LOSS_REGISTRY:
                raise ValueError(f"Distillation loss function with name '{name}' is already registered.")
            DISTILLATION_LOSS_REGISTRY[name] = func
            DISTILLATION_SETTINGS_REGISTRY[name] = loss_settings
        return func

    return decorator


def get_distillation_loss_fn(loss_name: str) -> DistillationLossFn:
    """Get the distillation loss function with a given name."""
    if loss_name not in DISTILLATION_LOSS_REGISTRY:
        raise ValueError(
            f"Unsupported loss mode: {loss_name}. Supported modes are: {list(DISTILLATION_LOSS_REGISTRY.keys())}"
        )
    return DISTILLATION_LOSS_REGISTRY[loss_name]


def get_distillation_loss_settings(loss_name: str) -> DistillationLossSettings:
    """Get the distillation loss settings with a given name."""
    if loss_name not in DISTILLATION_SETTINGS_REGISTRY:
        raise ValueError(
            f"Unsupported loss mode: {loss_name}. Supported modes are: {list(DISTILLATION_SETTINGS_REGISTRY.keys())}"
        )
    return DISTILLATION_SETTINGS_REGISTRY[loss_name]


def compute_distillation_loss_range(
    distillation_losses: torch.Tensor, response_mask: torch.Tensor
) -> dict[str, Metric]:
    """Compute min and max distillation loss over valid response tokens."""
    distillation_losses_response = distillation_losses[response_mask.bool()]
    return {
        "distillation/loss_min": Metric(AggregationType.MIN, distillation_losses_response.min()),
        "distillation/loss_max": Metric(AggregationType.MAX, distillation_losses_response.max()),
    }


def compute_topk_loss(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    data: TensorDict,
    student_logits: torch.Tensor,
    data_format: str,
    teacher_logits: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute the topk loss in logit processor.

    Returns:
    - distillation_losses: (bsz, seqlen/cp_size)
    - student_mass: (bsz, seqlen/cp_size)
    - teacher_mass: (bsz, seqlen/cp_size)
    """
    loss_mode = distillation_config.distillation_loss.loss_mode
    if loss_mode in ("reverse_kl_student_topk", "reverse_kl_student_topk_bucket"):
        # rl-distill fork: reverse KL on the STUDENT's top-k support; the teacher's logits for the same positions
        # come from an in-actor forward pass (see fsdp/teacher_in_actor.py), not from data["teacher_logprobs"].
        if config.strategy not in ("fsdp", "fsdp2"):
            raise NotImplementedError(f"reverse_kl_student_topk is implemented for FSDP only, got {config.strategy=}")
        if teacher_logits is None:
            raise ValueError(
                "reverse_kl_student_topk needs teacher_logits from the engine (padded Gemma 4 path); "
                "the remove-padding path does not provide them yet"
            )
        import verl.trainer.distillation.fsdp.losses as fsdp_losses

        outputs = fsdp_losses.compute_reverse_kl_student_topk(
            student_logits=student_logits, teacher_logits=teacher_logits, config=distillation_config
        )
        expected_shape = student_logits.shape[:2]
        for k, v in outputs.items():
            assert v.shape == expected_shape, f"Expected shape {expected_shape}, but got {v.shape} for {k=}."
        return outputs
    match config.strategy:
        case "fsdp" | "fsdp2":
            import verl.trainer.distillation.fsdp.losses as fsdp_losses

            if loss_mode == "forward_kl_topk":
                distillation_loss_fn = fsdp_losses.compute_forward_kl_topk
            elif loss_mode == "reverse_kl_topk":
                distillation_loss_fn = fsdp_losses.compute_reverse_kl_topk
            else:
                raise NotImplementedError(
                    f"FSDP top-k distillation: unsupported loss_mode={loss_mode!r}. "
                    f"Expected one of: 'forward_kl_topk', 'reverse_kl_topk'."
                )
        case "megatron":
            import verl.trainer.distillation.megatron.losses as megatron_losses

            if loss_mode == "forward_kl_topk":
                distillation_loss_fn = megatron_losses.compute_forward_kl_topk
            else:
                raise NotImplementedError(
                    f"Megatron top-k distillation currently only implements "
                    f"'forward_kl_topk'; got loss_mode={loss_mode!r}."
                )
        case _:
            raise NotImplementedError(f"Unsupported strategy: {config.strategy=}")

    outputs = distillation_loss_fn(
        student_logits=student_logits,
        teacher_topk_log_probs=data["teacher_logprobs"],
        teacher_topk_ids=data["teacher_ids"],
        config=distillation_config,
        data_format=data_format,
    )

    expected_shape = student_logits.shape[:2]
    for k, v in outputs.items():
        assert v.shape == expected_shape, f"Expected shape {expected_shape}, but got {v.shape} for {k=}."

    return outputs


def distillation_ppo_loss(
    config: ActorConfig,
    distillation_config: Optional[DistillationConfig],
    model_output: dict = None,
    data: TensorDict = None,
    dp_group=None,
    student_logits: torch.Tensor = None,
    data_format: str = "thd",
    teacher_logits: torch.Tensor = None,
):
    """Loss function used both for logit processor and final policy loss.
    - student_logits is not None, compute the topk loss in logit processor.
    - student_logits is None, compute final policy loss.

    [split sequence across sp/cp groups]
                   |
    [model forward and output logits: (bsz, seqlen/cp_size, vocab_size/tp_size)]
                   |
    [logits processor compute topk loss: (bsz, seqlen/cp_size)]
                   |
    [all gather topk loss across sp/cp groups: (bsz, seqlen)]
                   |
    [combine topk loss with policy loss]

    Args:
        config: Actor configuration.
        distillation_config: Distillation configuration.
        model_output: Model output, including log_probs, entropy.
        data: Micro input batch, contains
          - teacher_logprobs: (bsz, seqlen, topk)
          - teacher_ids: (bsz, seqlen, topk)
        student_logits: (bsz, seqlen/cp_size, vocab_size/tp_size).
        data_format: "thd" or "bshd", models not support THD format, e.g GPT-OSS, Qwen3.5

    Returns:
    - student_logits is not None, return the topk loss tensor (bsz, seqlen/cp_size).
    - student_logits is None, return the final policy loss scalar and metrics.
    """

    # Called as logits processor
    if student_logits is not None:
        return compute_topk_loss(
            config, distillation_config, data, student_logits, data_format, teacher_logits=teacher_logits
        )

    # Called as final policy loss
    distillation_loss_config = distillation_config.distillation_loss
    # rl-distill fork: the distillation PG loss normalises with config.global_batch_info, which ppo_loss() only refreshes
    # from the micro-batch afterwards -- set it first (otherwise the first micro-batch of a run is normalised by its own
    # token count with dp_size 1, and the first micro-batch of every later step by the previous step's token count).
    config.global_batch_info["dp_size"] = data["dp_size"]
    config.global_batch_info["batch_num_tokens"] = data["batch_num_tokens"]
    config.global_batch_info["global_batch_size"] = data["global_batch_size"]
    config.global_batch_info["loss_scale_factor"] = config.loss_scale_factor
    distill_loss, distill_metrics = distillation_loss(config, distillation_config, model_output, data)
    policy_loss, policy_metrics = ppo_loss(config, model_output, data, dp_group)
    if not distillation_loss_config.use_task_rewards:
        policy_loss = 0.0

    # Combine distillation with policy loss
    policy_metrics.update(distill_metrics)
    distillation_loss_coef = (
        distillation_loss_config.distillation_loss_coef if distillation_loss_config.use_task_rewards else 1.0
    )
    policy_loss += distill_loss * distillation_loss_coef
    policy_metrics["distillation/loss"] = Metric(value=distill_loss, aggregation=AggregationType.SUM)

    return policy_loss, policy_metrics


def distillation_loss(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    model_output: dict,
    data: TensorDict,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """
    Compute the distillation loss and related metrics.

    Returns:
    - distillation_loss: Aggregated distillation loss scalar.
    - distillation_metrics: Dictionary of metrics.
    """
    assert distillation_config is not None
    loss_config: DistillationLossConfig = distillation_config.distillation_loss
    distillation_loss_fn = get_distillation_loss_fn(loss_config.loss_mode)
    distillation_losses, distillation_metrics = distillation_loss_fn(
        config=config,
        distillation_config=distillation_config,
        model_output=model_output,
        data=data,
    )
    response_mask = data["response_mask"]
    loss_agg_mode = config.loss_agg_mode

    distillation_metrics.update(
        compute_distillation_loss_range(distillation_losses=distillation_losses, response_mask=response_mask)
    )
    if loss_config.loss_max_clamp is not None:
        # clamping min is for k1 loss which can be negative
        distillation_losses = distillation_losses.clamp(min=-loss_config.loss_max_clamp, max=loss_config.loss_max_clamp)

    if loss_config.use_policy_gradient:
        # Use negative distillation loss as reward, as done by https://thinkingmachines.ai/blog/on-policy-distillation/.
        policy_loss_fn = get_policy_loss_fn(loss_config.policy_loss_mode)
        for k, v in config.global_batch_info.items():
            loss_config.global_batch_info[k] = v
        log_prob = no_padding_2_padding(model_output["log_probs"], data)
        old_log_prob = data["old_log_probs"]
        if config.policy_loss.get("loss_mode", "vanilla") == "bypass_mode":
            # rl-distill fork: IcePop OPD on the same path as IcePop RL. The driver skipped the old-policy pass and set
            # old_log_probs = rollout (vLLM) log-probs; the actor's bypass_mode loss forms w = pi_train/pi_vLLM from this
            # training forward pass, masks it to the actor's rollout_correction band, and minimises -sg(w)*A*log pi.
            # Only the advantage differs from RL: A = -clip(k1) here, GRPO there.
            distillation_loss, pg_metrics = get_policy_loss_fn("bypass_mode")(
                old_log_prob=old_log_prob,
                log_prob=log_prob,
                advantages=-distillation_losses.detach(),
                response_mask=response_mask,
                loss_agg_mode=loss_agg_mode,
                config=config,
            )
        else:
            rollout_is_weights = data.get("rollout_is_weights", None)
            distillation_loss, pg_metrics = policy_loss_fn(
                old_log_prob=old_log_prob,
                log_prob=log_prob,
                advantages=-distillation_losses.detach(),
                response_mask=response_mask,
                loss_agg_mode=loss_agg_mode,
                config=loss_config,
                rollout_is_weights=rollout_is_weights,
            )
        pg_metrics = {f"distillation/{k.removeprefix('actor/')}": v for k, v in pg_metrics.items()}
        distillation_metrics.update(pg_metrics)
    else:
        # Directly backpropagate distillation loss as a supervised loss, as in https://arxiv.org/abs/2306.13649.
        distillation_loss = agg_loss(
            loss_mat=distillation_losses,
            loss_mask=response_mask,
            loss_agg_mode=loss_agg_mode,
            **config.global_batch_info,
        )

    return distillation_loss, distillation_metrics


@register_distillation_loss(DistillationLossSettings(names=["forward_kl_topk"], use_topk=True))  # type: ignore[arg-type]
def compute_forward_kl_topk(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    model_output: dict,
    data: TensorDict,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute forward KL distillation loss and related metrics using top-k log probabilities.

    Returns:
    - distillation_losses: (bsz, resp_len)
    - distillation_metrics: Dictionary of metrics.
    """
    # topk loss has been computed in logits processor
    distillation_losses = no_padding_2_padding(model_output["distillation_losses"], data)
    student_mass = no_padding_2_padding(model_output["student_mass"], data)
    teacher_mass = no_padding_2_padding(model_output["teacher_mass"], data)
    response_mask_bool = data["response_mask"].bool()
    assert distillation_losses.shape == student_mass.shape == teacher_mass.shape == response_mask_bool.shape

    # Log amount of mass in the top-k log probabilities for both student and teacher.
    student_mass = student_mass[response_mask_bool]
    teacher_mass = teacher_mass[response_mask_bool]
    distillation_metrics = {
        "distillation/student_mass": student_mass.mean().item(),
        "distillation/student_mass_min": Metric(AggregationType.MIN, student_mass.min()),
        "distillation/student_mass_max": Metric(AggregationType.MAX, student_mass.max()),
        "distillation/teacher_mass": teacher_mass.mean().item(),
        "distillation/teacher_mass_min": Metric(AggregationType.MIN, teacher_mass.min()),
        "distillation/teacher_mass_max": Metric(AggregationType.MAX, teacher_mass.max()),
    }

    # Due to use of top-k, student and teacher distributions don't sum to 1 -> divergences can be negative.
    distillation_losses = distillation_losses.clamp_min(0.0)

    return distillation_losses, distillation_metrics


@register_distillation_loss(DistillationLossSettings(names=["reverse_kl_topk"], use_topk=True))  # type: ignore[arg-type]
def compute_reverse_kl_topk(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    model_output: dict,
    data: TensorDict,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute reverse KL distillation loss on teacher's top-k support.

    Reverse KL is KL(student || teacher), mode-seeking — pushes the student to
    concentrate on teacher's peaks rather than cover all teacher-supported
    tokens (which forward KL does). Natural objective for on-policy
    distillation: the outer expectation is already over student samples.

    Support approximation: partial sum over teacher's top-k indices (same
    payload as forward_kl_topk — no extra teacher work). Student mass outside
    teacher's top-k contributes zero direct loss, but softmax backprop still
    pushes mass toward teacher's support because Q depends on full student
    logits.

    Returns:
      - distillation_losses: (bsz, resp_len)
      - distillation_metrics: dict with student_mass / teacher_mass stats
    """
    distillation_losses = no_padding_2_padding(model_output["distillation_losses"], data)
    student_mass = no_padding_2_padding(model_output["student_mass"], data)
    teacher_mass = no_padding_2_padding(model_output["teacher_mass"], data)
    response_mask_bool = data["response_mask"].bool()
    assert distillation_losses.shape == student_mass.shape == teacher_mass.shape == response_mask_bool.shape

    student_mass = student_mass[response_mask_bool]
    teacher_mass = teacher_mass[response_mask_bool]
    distillation_metrics = {
        "distillation/student_mass": student_mass.mean().item(),
        "distillation/student_mass_min": Metric(AggregationType.MIN, student_mass.min()),
        "distillation/student_mass_max": Metric(AggregationType.MAX, student_mass.max()),
        "distillation/teacher_mass": teacher_mass.mean().item(),
        "distillation/teacher_mass_min": Metric(AggregationType.MIN, teacher_mass.min()),
        "distillation/teacher_mass_max": Metric(AggregationType.MAX, teacher_mass.max()),
    }

    # Partial-sum reverse KL on teacher's top-k support can be negative when
    # student mass on that support < teacher mass (typically early in training).
    # We clamp to 0 because allowing negative values lets the optimizer find a
    # degenerate minimum at Q(v) = P(v)/e (loss ≈ -teacher_mass/e per position)
    # by pushing student mass OFF teacher's top-k entirely. This clamp blocks
    # that escape route. Same convention as forward_kl_topk.
    distillation_losses = distillation_losses.clamp_min(0.0)

    return distillation_losses, distillation_metrics


@register_distillation_loss(  # type: ignore[arg-type]
    DistillationLossSettings(names=["reverse_kl_student_topk"], use_topk=True, teacher_in_actor=True)
)
def compute_reverse_kl_student_topk(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    model_output: dict,
    data: TensorDict,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Reverse KL truncated to the *student's* top-k support (rl-distill fork).

    Same per-token payload as ``reverse_kl_topk`` (``distillation_losses``, ``student_mass``, ``teacher_mass``) but the
    support is the student's own top-k, so every token the student puts mass on is inside the sum and the loss cannot
    be lowered by leaking mass into an unseen tail (the failure mode of the teacher-support version, 2026-09-13).
    ``student_mass`` is the student's top-k mass (>= 0.99 by construction); ``teacher_mass`` is the teacher's mass on
    the student's top-k -- their gap is the diagnostic to watch (should stay small and stable).
    """
    return compute_reverse_kl_topk(config, distillation_config, model_output, data)


@register_distillation_loss(  # type: ignore[arg-type]
    DistillationLossSettings(names=["reverse_kl_student_topk_bucket"], use_topk=True, teacher_in_actor=True)
)
def compute_reverse_kl_student_topk_bucket(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    model_output: dict,
    data: TensorDict,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """``reverse_kl_student_topk`` plus the tail bucket (rl-distill fork).

    Adds (1 - Q_k) * (log(1 - Q_k) - log(1 - P_k)) per position, i.e. the KL between the (k+1)-bucket distributions
    {top-k tokens, everything else}. The sum is then a proper lower bound of the full reverse KL that is sensitive to the
    student's tail mass: spreading mass outside its own top-k (the slow flattening seen at steps 100-130 on 2026-09-14,
    student top-128 mass 0.9987 -> 0.988) raises the loss instead of hiding from it.
    """
    return compute_reverse_kl_topk(config, distillation_config, model_output, data)


@register_distillation_loss(
    DistillationLossSettings(names=["kl", "k1", "abs", "mse", "k2", "low_var_kl", "k3"], use_estimator=True)
)  # type: ignore[arg-type]
def compute_distillation_loss_reverse_kl_estimator(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    model_output,
    data: TensorDict,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """
    Compute the distillation loss and related metrics using single-sample KL estimators.

    Uses the kl_penalty function from core_algos which supports various KL divergence
    estimators: "kl", "k1", "abs", "mse", "k2", "low_var_kl", "k3".

    Returns:
    - distillation_losses: (bsz, resp_len)
    - distillation_metrics: Dictionary of metrics.
    """
    student_log_probs = no_padding_2_padding(model_output["log_probs"], data)
    teacher_log_probs = no_padding_2_padding(data["teacher_logprobs"], data).squeeze(-1)
    response_mask_bool = data["response_mask"].bool()
    assert teacher_log_probs.shape == student_log_probs.shape == response_mask_bool.shape

    loss_config: DistillationLossConfig = distillation_config.distillation_loss
    distillation_losses = kl_penalty(
        logprob=student_log_probs, ref_logprob=teacher_log_probs, kl_penalty=loss_config.loss_mode
    )
    # Always log k1 and k3 estimators as monitoring metrics, regardless of which
    # is the loss. k1 = student_lp - teacher_lp; mean(k1) is a biased low-variance
    # estimator of -KL(student||teacher) (so should drift from negative toward 0).
    # k3 = exp(teacher_lp - student_lp) - (teacher_lp - student_lp) - 1 is the
    # unbiased non-negative estimator of KL(student||teacher).
    k1_losses = student_log_probs - teacher_log_probs
    k3_losses = kl_penalty(logprob=student_log_probs, ref_logprob=teacher_log_probs, kl_penalty="k3")
    metrics = {
        "distillation/k1": Metric(AggregationType.MEAN, k1_losses[response_mask_bool].mean()),
        "distillation/k3": Metric(AggregationType.MEAN, k3_losses[response_mask_bool].mean()),
        # Magnitude of the active estimator (since some can be negative per token).
        "distillation/abs_loss": Metric(AggregationType.MEAN, distillation_losses[response_mask_bool].abs().mean()),
    }
    return distillation_losses, metrics
