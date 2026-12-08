from collections.abc import Sequence
import logging
import os
import time
from typing import Any, TypeAlias

import jax
import jax.numpy as jnp
import numpy as np
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

from mme_vla_suite.models.integration.history_observation import HistAugObservation
from mme_vla_suite.models.integration.history_pi0 import HistoryPi0
from mme_vla_suite.shared.frame_gate import make_gate
from mme_vla_suite.shared.mem_buffer import MemoryBuffer, MemoryBufferRecurrent

class MME_VLA_Policy:
    def __init__(
        self,
        model: HistoryPi0,
        *,
        seed: int = 42,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        norm_stats: dict[str, _transforms.NormStats] | None = None,
        use_quantiles: bool = False,
    ):
        self._model = model
        self._seed = seed
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}

        self._sample_actions = nnx_utils.module_jit(model.sample_actions)
        self._vision_encode = nnx_utils.module_jit(model.vision_encode)
        
        
        self.config = model.history_config
        self.mem_buffer = None
        
        # Layer 1 gate, set per run from the environment: MME_GATE=none|pixel|codec, MME_GATE_THRESHOLD=8.
        self.gate_kind = os.environ.get("MME_GATE", "none")
        self.gate_threshold = float(os.environ.get("MME_GATE_THRESHOLD", "8"))
        logging.info(f"Layer 1 gate: {self.gate_kind} (threshold {self.gate_threshold})")
        # Layer 2: MME_MEMORY=even|nudge|grips|l2a|l2b, MME_NUDGE=k frames (memory_select.py),
        # MME_L2_FLOOR / MME_L2_WINDOW for l2a and l2b (layer2_select.py).
        self.memory_rule = os.environ.get("MME_MEMORY", "even")
        self.memory_nudge = int(os.environ.get("MME_NUDGE", "0"))
        self._episodes = 0                 # a different nudge seed for each episode
        self.l2_floor = float(os.environ.get("MME_L2_FLOOR", "0.5"))
        self.l2_window = int(os.environ.get("MME_L2_WINDOW", "4"))
        logging.info(f"Layer 2 memory rule: {self.memory_rule} (nudge +-{self.memory_nudge}, "
                     f"floor {self.l2_floor}, window +-{self.l2_window})")

        self.state_norm_stats = norm_stats['state']
        self.use_quantiles = use_quantiles
        
        self.reset()
        if isinstance(self.mem_buffer, MemoryBuffer) and self.mem_buffer.gate is not None:
            # The gate sends SigLIP 1..16 frames at a time; compile every size now, not mid-episode.
            logging.info(f"Layer 1 gate: SigLIP warm-up took {self.mem_buffer.warm_up():.0f} s")
        
    
    def _prepare_mem_buffer(self):
        if self.config is None or self.config.representation_type == "symbolic":
            self.mem_buffer = None
        elif self.config.representation_type == "recurrent":
            self.mem_buffer = MemoryBufferRecurrent(
                num_views=self.config.num_views,
                img_emb_dim=self.config.memory_feature.img.input_dim,
                pos_emb_dim=self.config.memory_feature.pos.input_dim,
                state_emb_dim=self.config.memory_feature.state.input_dim,
                input_obs_horizon=self.config.streaming_obs_horizon,
                max_recur_steps=self.config.recurrent_memory.max_recur_steps,
                max_video_steps=self.config.recurrent_memory.max_pretraj_steps,
                prepare_buffer=True, vision_enc_fn=self._vision_encode,
            )
        else:
            self.mem_buffer = MemoryBuffer(
                num_views=self.config.num_views,
                img_emb_dim=self.config.memory_feature.img.input_dim,
                pos_emb_dim=self.config.memory_feature.pos.input_dim,
                state_emb_dim=self.config.memory_feature.state.input_dim,
                compute_token_drop_score = self.config.perceptual_memory.type == "token_dropping",
                token_drop_stride=self.config.streaming_obs_horizon // 2,
                prepare_buffer=True, vision_enc_fn=self._vision_encode,
                gate=make_gate(self.gate_kind, self.gate_threshold),   # a fresh gate for each episode
                select=self.memory_rule, nudge=self.memory_nudge, select_seed=self._seed * 100003 + self._episodes,
                l2_floor=self.l2_floor, l2_window=self.l2_window,
            )

    @override
    def infer(self, obs: dict) -> dict:
        if self.config is not None and self.config.representation_type != "symbolic":
            assert len(self.mem_buffer._history_feats) > 0, \
                "history feats is empty, add buffer first"
                                        
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._prepare_history(inputs)
        inputs = self._input_transform(inputs)
        observation = HistAugObservation.from_dict(
            jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
        )
        self._rng, sample_rng = jax.random.split(self._rng)
    
        start_time = time.monotonic()
        actions = self._sample_actions(sample_rng, observation, **self._sample_kwargs)
        jax.block_until_ready(actions)  # jax returns before the GPU finishes, so wait or the timer reads too low
        model_time = time.monotonic() - start_time
        outputs = {
            "state": observation.state,
            "actions": actions,
        }
        outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)      
        outputs = self._output_transform(outputs)
        outputs["infer_time_ms"] = model_time * 1000
        if isinstance(self.mem_buffer, MemoryBuffer) and self.mem_buffer.select != "even":
            outputs["memory_info"] = dict(self.mem_buffer.last_select_info)
        
        return outputs
    
    @override
    def reset(self) -> None:
        del self.mem_buffer
        self._episodes += 1
        self._prepare_mem_buffer()
        self.step_idx = -1  
        self.exec_start_idx = 0
        self._rng = jax.random.key(self._seed)
            
    
    def add_buffer(self, obs: dict) -> dict | None:
        if self.mem_buffer is None:
            return None
        images = obs["images"]
        states = obs["state"]
        if obs.get("exec_start_idx", 0) > 0: # has video
            self.exec_start_idx = obs["exec_start_idx"]
        
        step_idx_list = list(range(self.step_idx+1, self.step_idx + len(images) + 1))
        if self.exec_start_idx > 0:
            self.mem_buffer.force_keep_step = self.exec_start_idx   # the gate always keeps the start of execution
        info = self.mem_buffer.add_buffer(images, states, step_idx_list)
        self.step_idx += len(images)
        return info

    def _normalize_state(self, state):
        if self.use_quantiles:
            return (state - self.state_norm_stats.q01) / (self.state_norm_stats.q99 - self.state_norm_stats.q01 + 1e-6) * 2.0 - 1.0
        else:
            return (state - self.state_norm_stats.mean) / (self.state_norm_stats.std + 1e-6)

    def _prepare_history(self, inputs: dict) -> dict:
        if self.config is None or self.config.representation_type == "symbolic":
            return inputs
        
        if self.config.representation_type == "recurrent":
            history_feats_gather_fn = self.mem_buffer.default_history_feats_gather_fn
            recur_image_emb, recur_pos_emb, recur_state_emb, recur_mask = \
                self.mem_buffer.prepare_token_recurrent(
                    self.step_idx, self.exec_start_idx, history_feats_gather_fn)
            inputs["recur_image_emb"] = recur_image_emb
            inputs["recur_pos_emb"] = recur_pos_emb
            inputs["recur_state_emb"] = self._normalize_state(recur_state_emb)
            inputs["recur_mask"] = recur_mask
        elif self.config.representation_type == "perceptual":
            history_feats_gather_fn = self.mem_buffer.default_history_feats_gather_fn
            token_budget = self.config.budget
            
            if self.config.perceptual_memory.type == "token_dropping":
                static_image_emb, static_pos_emb, static_state_emb, static_mask = \
                    self.mem_buffer.prepare_token_dropping(
                        self.step_idx, token_budget, history_feats_gather_fn)
            else:
                token_per_image = self.config.token_per_image
                static_image_emb, static_pos_emb, static_state_emb, static_mask = \
                    self.mem_buffer.prepare_frame_sampling(
                        self.step_idx, token_budget, token_per_image, history_feats_gather_fn)
            
            inputs["static_image_emb"] = static_image_emb
            inputs["static_pos_emb"] = static_pos_emb
            inputs["static_state_emb"] = self._normalize_state(static_state_emb)
            inputs["static_mask"] = static_mask
        else:
            raise ValueError(f"Not supported representation type: {self.config.representation_type}")
        
    
        return inputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata