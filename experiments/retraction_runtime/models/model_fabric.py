import os
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
)


class LoRAModelFabric:
    @staticmethod
    def apply_basic_config(base_model, tokenizer):
        if tokenizer.eos_token is None:
            tokenizer.add_special_tokens({"eos_token": "<|endoftext|>"})
            base_model.resize_token_embeddings(len(tokenizer))
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        base_model.config.pad_token_id = tokenizer.pad_token_id
        base_model.config.eos_token_id = tokenizer.eos_token_id
        base_model.config.bos_token_id = tokenizer.bos_token_id
        base_model.generation_config.pad_token_id = tokenizer.pad_token_id
        base_model.generation_config.eos_token_id = tokenizer.eos_token_id
        base_model.generation_config.bos_token_id = tokenizer.bos_token_id

        return base_model, tokenizer

    @staticmethod
    def get_qwen_7b_instruct(torch_dtype=torch.bfloat16):
        model_name = "Qwen/Qwen2.5-7B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            # pad_token="<|endoftext|>",
        )

        tokenizer.padding_side = "left"

        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
            device_map={"": 0},
            trust_remote_code=True,
            attn_implementation="eager",
        )

        return LoRAModelFabric.apply_basic_config(base_model, tokenizer)

    @staticmethod
    def get_qwen3_1_7b(torch_dtype=torch.bfloat16):
        model_name = "Qwen/Qwen3-1.7B"
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
        )

        tokenizer.padding_side = "left"

        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
            device_map={"": 0},
            trust_remote_code=True,
            attn_implementation="eager",
        )

        return LoRAModelFabric.apply_basic_config(base_model, tokenizer)

    @staticmethod
    def get_qwen3_8b(torch_dtype=torch.bfloat16):
        model_name = "Qwen/Qwen3-8B"
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
        )

        tokenizer.padding_side = "left"

        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
            device_map={"": 0},
            trust_remote_code=True,
            attn_implementation="eager",
        )

        return LoRAModelFabric.apply_basic_config(base_model, tokenizer)

    @staticmethod
    def get_falcon_7b_instruct(torch_dtype=torch.bfloat16):
        model_name = "tiiuae/falcon-7b-instruct"
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            # pad_token="<|endoftext|>",
        )

        tokenizer.padding_side = "left"

        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
            device_map={"": 0},
            trust_remote_code=True,
            attn_implementation="eager",
        )

        return LoRAModelFabric.apply_basic_config(base_model, tokenizer)

    @staticmethod
    def get_llama3_8b(torch_dtype=torch.bfloat16):
        model_name = "meta-llama/Meta-Llama-3-8B"
        hf_token = os.environ["HF_TOKEN"]

        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            token=hf_token,
        )

        tokenizer.padding_side = "left"

        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
            device_map={"": 0},
            trust_remote_code=True,
            token=hf_token,
        )

        return LoRAModelFabric.apply_basic_config(base_model, tokenizer)

    @staticmethod
    def get_llama3_8b_instruct(torch_dtype=torch.bfloat16):
        model_name = "meta-llama/Meta-Llama-3-8B-Instruct"
        hf_token = os.environ["HF_TOKEN"]

        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            token=hf_token,
        )

        tokenizer.padding_side = "left"

        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
            device_map={"": 0},
            trust_remote_code=True,
            token=hf_token,
        )

        return LoRAModelFabric.apply_basic_config(base_model, tokenizer)

    @staticmethod
    def get_llama31_8b_instruct(torch_dtype=torch.bfloat16):
        model_name = "meta-llama/Meta-Llama-3.1-8B-Instruct"
        hf_token = os.environ["HF_TOKEN"]

        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            token=hf_token,
        )

        tokenizer.padding_side = "left"

        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
            device_map={"": 0},
            trust_remote_code=True,
            token=hf_token,
        )

        return LoRAModelFabric.apply_basic_config(base_model, tokenizer)

    @staticmethod
    def get_llama31_8b(torch_dtype=torch.bfloat16):
        model_name = "meta-llama/Meta-Llama-3.1-8B"
        hf_token = os.environ["HF_TOKEN"]

        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            token=hf_token,
        )

        tokenizer.padding_side = "left"

        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
            device_map={"": 0},
            trust_remote_code=True,
            token=hf_token,
        )

        return LoRAModelFabric.apply_basic_config(base_model, tokenizer)

    @staticmethod
    def get_llama31_70b(torch_dtype=torch.bfloat16):
        # 70B does not fit on a single 80GB GPU in bf16 (~140GB); shard across all
        # visible GPUs with device_map="auto". Inputs stay on cuda:0 (the embedding
        # device) and HF dispatches the forward across shards, matching the train
        # loop which moves batches to "cuda".
        #
        # max_memory covers ONLY the GPUs (no "cpu" key) so accelerate never
        # offloads to CPU/meta — CPU offload leaves base weights on the meta device
        # and backward then fails with "expected device meta but got cuda:0". If
        # the model does not fit on the visible GPUs it raises here instead, which
        # is the signal to expose more GPUs via CUDA_VISIBLE_DEVICES.
        model_name = "meta-llama/Llama-3.1-70B"
        hf_token = os.environ["HF_TOKEN"]

        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            token=hf_token,
        )

        tokenizer.padding_side = "left"

        # Optional bitsandbytes quantization of the frozen base (env QUANT):
        #   QUANT=nf4  -> 4-bit NF4 QLoRA (~40GB, fits one H200/A100)
        #   QUANT=int8 -> 8-bit (~71GB)
        #   unset/none -> bf16 (needs ~141GB; multi-GPU or a 141GB card)
        # LoRA adapters stay in fp32/bf16, so the custom optimizers are unchanged.
        quant = os.environ.get("QUANT", "none").lower()
        quant_config = None
        if quant in ("nf4", "4bit", "int4"):
            from transformers import BitsAndBytesConfig
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_use_double_quant=True,
            )
        elif quant in ("int8", "8bit"):
            from transformers import BitsAndBytesConfig
            quant_config = BitsAndBytesConfig(load_in_8bit=True)

        n_gpus = torch.cuda.device_count()
        if n_gpus <= 1:
            # single GPU (e.g. one H200): whole model on cuda:0. bf16 needs ~141GB
            # (OOMs on smaller cards -> use QUANT); quantized fits with room to spare.
            device_map = {"": 0}
            max_memory = None
        else:
            # multi-GPU bf16: shard across GPUs, GPU-only (no "cpu" key -> no CPU/meta
            # offload, which would crash backward with "expected device meta").
            device_map = "auto"
            per_gpu = os.environ.get("MAX_GPU_MEM", "76GiB")
            max_memory = {i: per_gpu for i in range(n_gpus)}

        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
            device_map=device_map,
            max_memory=max_memory,
            quantization_config=quant_config,
            trust_remote_code=True,
            token=hf_token,
        )

        return LoRAModelFabric.apply_basic_config(base_model, tokenizer)

    @staticmethod
    def get_llama3_1b_instruct(torch_dtype=torch.bfloat16):
        model_name = "meta-llama/Llama-3.2-1B-Instruct"
        hf_token = os.environ["HF_TOKEN"]

        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            token=hf_token,
        )

        tokenizer.padding_side = "left"

        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
            device_map={"": 0},
            trust_remote_code=True,
            token=hf_token,
        )

        return LoRAModelFabric.apply_basic_config(base_model, tokenizer)

    @staticmethod
    def get_llama3_1b(torch_dtype=torch.bfloat16):
        model_name = "meta-llama/Llama-3.2-1B"
        hf_token = os.environ["HF_TOKEN"]

        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            token=hf_token,
        )

        tokenizer.padding_side = "left"

        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
            device_map={"": 0},
            trust_remote_code=True,
            token=hf_token,
        )

        return LoRAModelFabric.apply_basic_config(base_model, tokenizer)

    @staticmethod
    def get_qwen3_32b(torch_dtype=torch.bfloat16):
        # Qwen3-32B in bf16 is ~62GB of weights. It fits one H200 (143GB) with room
        # to spare; on an A100-80GB it fits but is tight, so train it there with
        # gradient checkpointing (--grad-checkpointing) and/or a smaller batch, or
        # shard across two A100s by exposing two GPUs. Same device_map / QUANT logic
        # as get_llama31_70b: GPU-only max_memory (no "cpu" key) so accelerate never
        # offloads to CPU/meta, which would crash backward.
        model_name = "Qwen/Qwen3-32B"

        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
        )
        tokenizer.padding_side = "left"

        # The base stays frozen during LoRA training. FP8 uses TorchAO's
        # per-channel E4M3 weight-only format while adapter math stays fp32/bf16.
        quant = os.environ.get("QUANT", "none").lower()
        quant_config = None
        if quant in ("nf4", "4bit", "int4"):
            from transformers import BitsAndBytesConfig
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_use_double_quant=True,
            )
        elif quant in ("int8", "8bit"):
            from transformers import BitsAndBytesConfig
            quant_config = BitsAndBytesConfig(load_in_8bit=True)
        elif quant in ("fp8", "float8"):
            try:
                from torchao.quantization import Float8WeightOnlyConfig
                from transformers import TorchAoConfig
            except ImportError as exc:
                raise ImportError(
                    "FP8 quantization requires torchao. Install a version compatible "
                    "with the active PyTorch build (torchao==0.15.0 for torch==2.8.*)."
                ) from exc
            quant_config = TorchAoConfig(
                quant_type=Float8WeightOnlyConfig(),
            )
            print("Loading Qwen3-32B with FP8 weight-only quantization (TorchAO).")
        elif quant not in ("", "none", "bf16", "bfloat16"):
            raise ValueError(
                f"Unsupported QUANT={quant!r} for Qwen3-32B. "
                "Use none, bf16, nf4, int8, or fp8."
            )

        n_gpus = torch.cuda.device_count()
        per_gpu = os.environ.get("MAX_GPU_MEM", "76GiB")
        if n_gpus <= 1:
            device_map = {"": 0}
            max_memory = {0: per_gpu}
        else:
            device_map = "auto"
            max_memory = {i: per_gpu for i in range(n_gpus)}

        # sdpa (built-in, no extra dep) is far faster than eager for 32B; prefer
        # flash_attention_2 when the package is available (ATTN env can override).
        attn = os.environ.get("ATTN_IMPL", "sdpa")
        try:
            base_model = AutoModelForCausalLM.from_pretrained(
                model_name, dtype=torch_dtype, low_cpu_mem_usage=True,
                use_safetensors=True, device_map=device_map, max_memory=max_memory,
                quantization_config=quant_config, trust_remote_code=True,
                attn_implementation=attn,
            )
        except (ImportError, ValueError):
            base_model = AutoModelForCausalLM.from_pretrained(
                model_name, dtype=torch_dtype, low_cpu_mem_usage=True,
                use_safetensors=True, device_map=device_map, max_memory=max_memory,
                quantization_config=quant_config, trust_remote_code=True,
                attn_implementation="sdpa",
            )

        return LoRAModelFabric.apply_basic_config(base_model, tokenizer)

    SUPPORTED_MODELS = {
        "qwen2.5-7b-instruct": "get_qwen_7b_instruct",
        "qwen/qwen2.5-7b-instruct": "get_qwen_7b_instruct",
        "qwen3-1.7b": "get_qwen3_1_7b",
        "qwen/qwen3-1.7b": "get_qwen3_1_7b",
        "qwen3-8b": "get_qwen3_8b",
        "qwen/qwen3-8b": "get_qwen3_8b",
        "qwen3-32b": "get_qwen3_32b",
        "qwen/qwen3-32b": "get_qwen3_32b",
        "tiiuae/falcon-7b-instruct": "get_falcon_7b_instruct",
        "falcon-7b-instruct": "get_falcon_7b_instruct",
        "meta-llama/meta-llama-3-8b-instruct": "get_llama3_8b_instruct",
        "meta-llama-3-8b-instruct": "get_llama3_8b_instruct",
        "meta-llama/meta-llama-3-8b": "get_llama3_8b",
        "meta-llama-3-8b": "get_llama3_8b",
        "meta-llama/meta-llama-3.1-8b-instruct": "get_llama31_8b_instruct",
        "meta-llama-3.1-8b-instruct": "get_llama31_8b_instruct",
        "meta-llama/meta-llama-3.1-8b": "get_llama31_8b",
        "meta-llama-3.1-8b": "get_llama31_8b",
        "meta-llama/llama-3.1-70b": "get_llama31_70b",
        "llama-3.1-70b": "get_llama31_70b",
        "meta-llama/meta-llama-3.2-1b-instruct": "get_llama3_1b_instruct",
        "meta-llama/llama-3.2-1b-instruct": "get_llama3_1b_instruct",
        "llama-3.2-1b-instruct": "get_llama3_1b_instruct",
        "meta-llama/meta-llama-3.2-1b": "get_llama3_1b",
        "llama-3.2-1b": "get_llama3_1b",
    }

    @classmethod
    def get_model(cls, model_name):
        if model_name is None:
            raise ValueError("model_name must be provided.")

        normalized = model_name.strip().lower()
        method_name = cls.SUPPORTED_MODELS.get(normalized)
        if method_name is None:
            supported = ", ".join(sorted(cls.SUPPORTED_MODELS.keys()))
            raise ValueError(
                f"Unsupported model '{model_name}'. Supported: {supported}"
            )

        model_factory = getattr(cls, method_name)
        return model_factory()
