"""Hush as a custom CPU pooling model for the vLLM 0.11.2 V1 engine."""

import json
import os
from importlib.metadata import version

import torch
from torch import nn
from transformers import AutoConfig, PretrainedConfig
from vllm import LLM, ModelRegistry
from vllm.model_executor.layers.pooler import Pooler
from vllm.model_executor.model_loader import BaseModelLoader, register_model_loader
from vllm.pooling_params import PoolingParams

from hush_torch import HushStep


class HushConfig(PretrainedConfig):
    model_type = "hush"


class FramePooler(Pooler):
    def get_supported_tasks(self):
        return {"embed"}

    def forward(self, hidden_states, pooling_metadata):
        # One scheduled token per request. Normalization would destroy GRU state.
        if hidden_states.shape != (len(pooling_metadata.prompt_lens), 2272):
            raise ValueError("one row per Hush request is required")
        return hidden_states


class HushForPooling(nn.Module):
    is_pooling_model = True
    is_attention_free = True
    default_pooling_type = "LAST"

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        self.pooler = FramePooler()
        capacity = vllm_config.model_config.hf_config.vocab_size
        self.register_buffer("slots", torch.zeros(capacity, 1760, dtype=torch.float32),
                             persistent=False)
        self.calls = self.rows = 0

    def embed_input_ids(self, input_ids):
        return self.slots.index_select(0, input_ids.flatten().long())

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if inputs_embeds is not None or input_ids is None:
            raise ValueError("expected scheduled slot IDs")
        x = self.embed_input_ids(input_ids)
        y = self.step(x)
        self.calls += 1
        self.rows += len(x)
        return y


@register_model_loader("hush")
class HushLoader(BaseModelLoader):
    def download_model(self, model_config):
        # Only monitor_export's local checkpoint is accepted.
        pass

    def load_weights(self, model, model_config):
        model.step = HushStep(model_config.model)


def _identity(model):
    return os.getpid(), model.slots.data_ptr(), model.calls, model.rows


def _typename(obj):
    return type(obj).__module__ + "." + type(obj).__name__


class VllmEngine:
    """Synchronous slot lifetime runs from submission through encode completion."""

    def __init__(self, directory, streams):
        if version("vllm").split("+")[0] != "0.11.2":
            raise RuntimeError("this adapter targets vLLM 0.11.2")
        if not 1 <= streams <= 32:
            raise ValueError("Hush supports batches of 1 to 32 independent hops")
        capacity = 8 if streams <= 8 else 32
        AutoConfig.register("hush", HushConfig)
        ModelRegistry.register_model("HushForPooling", HushForPooling)
        # Transformers config fields describe the request interface. There
        # are no Transformer blocks, attention heads or tokenized audio.
        config = dict(model_type="hush", architectures=["HushForPooling"],
                      vocab_size=capacity, hidden_size=1760, num_hidden_layers=0,
                      num_attention_heads=1, max_position_embeddings=16,
                      torch_dtype="float32", use_cache=False)
        (directory / "config.json").write_text(json.dumps(config))
        self.llm = LLM(
            model=str(directory.resolve()), load_format="hush", runner="pooling",
            model_impl="vllm", skip_tokenizer_init=True, dtype="float32",
            enforce_eager=True, enable_prefix_caching=False,
            enable_chunked_prefill=False, async_scheduling=False,
            max_model_len=16, max_num_seqs=capacity, max_num_batched_tokens=max(16, capacity),
            tensor_parallel_size=1, distributed_executor_backend="uni",
            disable_log_stats=True, seed=0,
        )
        core = self.llm.llm_engine.engine_core.engine_core
        self.route = dict(engine=_typename(self.llm.llm_engine),
                          scheduler=_typename(core.scheduler),
                          executor=_typename(core.model_executor))
        if "embed" not in self.llm.supported_tasks:
            raise RuntimeError("pooling model registration failed")
        # apply_model only binds the CPU input buffer and reads counters.
        # vLLM 0.11.2 requires prompt_token_ids in pooling request outputs.
        # Each ID indexes its own row. Do not reuse a slot while in flight.
        slots, = self.llm.apply_model(lambda model: model.slots)
        pid, ptr, _, _ = self.counters()
        if pid != os.getpid() or slots.device.type != "cpu" or ptr != slots.data_ptr():
            raise RuntimeError("expected exactly one in-process CPU worker")
        self.inputs = slots.numpy()[:streams]
        self.prompts = [{"prompt_token_ids": [i]} for i in range(streams)]
        self.prefixes = [self.prompts[:n] for n in range(streams + 1)]
        self.params = PoolingParams(normalize=False)
        self.submissions = 0

    def counters(self):
        identity, = self.llm.apply_model(_identity)
        return identity

    def begin(self):
        self.initial = self.counters()
        self.submissions = 0

    def __call__(self, x, y):
        # A slot identifies a row in this batch, not a persistent audio stream.
        # All history arrives within x, so shrinking and reordering are safe.
        n = len(x)
        if not 1 <= n <= len(self.inputs) or x.shape != (n, 1760) or y.shape != (n, 2272):
            raise ValueError("invalid Hush input/output shape")
        self.inputs[:n] = x
        outputs = self.llm.encode(self.prefixes[n], pooling_params=self.params,
                                  pooling_task="embed", use_tqdm=False)
        if len(outputs) != len(y):
            raise RuntimeError("incomplete vLLM response")
        for i, result in enumerate(outputs):
            if (not result.finished or result.num_cached_tokens or
                    result.prompt_token_ids != [i]):
                raise RuntimeError("cached, unfinished or reordered vLLM frame")
            row = result.outputs.data
            if row.shape != (2272,) or row.dtype != torch.float32 or row.device.type != "cpu":
                raise RuntimeError("unexpected vLLM pooling result")
            y[i] = row.numpy()
        self.submissions += 1

    def evidence(self, ticks, expected_rows=None):
        before = self.initial
        after = self.counters()
        forwards = after[2] - before[2]
        rows = after[3] - before[3]
        if expected_rows is None:
            expected_rows = ticks * len(self.prompts)
        if (after[:2] != before[:2] or self.submissions != ticks or
                not ticks <= forwards <= rows or rows != expected_rows):
            raise RuntimeError("vLLM execution counters disagree with submitted frames")
        return dict(**self.route, worker_pid=after[0], encode_calls=self.submissions,
                    forwards=forwards, scheduled_rows=rows, cached_rows=0)
