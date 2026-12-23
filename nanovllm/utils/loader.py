import os
from glob import glob
import torch
from torch import nn
from safetensors import safe_open


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)


def load_model(model: nn.Module, path: str):
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    files = sorted(glob(os.path.join(path, "*.safetensors")))
    for index, file in enumerate(files, 1):
        print(f"[rank {torch.distributed.get_rank()}] weight shard {index}/{len(files)} {os.path.basename(file)}", flush=True)
        with safe_open(file, "pt", "cpu") as f:
            for weight_name in f.keys():
                if ".experts." in weight_name:
                    prefix, suffix = weight_name.split(".experts.", 1)
                    experts = model.get_submodule(prefix + ".experts")
                    if hasattr(experts, "load_expert_weight"):
                        expert_id, projection, name = suffix.split(".")
                        if name != "weight":
                            raise ValueError(f"Unexpected expert parameter {weight_name}")
                        experts.load_expert_weight(int(expert_id), projection, f.get_tensor(weight_name))
                        continue
                for k in packed_modules_mapping:
                    if k in weight_name:
                        v, shard_id = packed_modules_mapping[k]
                        param_name = weight_name.replace(k, v)
                        param = model.get_parameter(param_name)
                        weight_loader = getattr(param, "weight_loader")
                        weight_loader(param, f.get_tensor(weight_name), shard_id)
                        break
                else:
                    param = model.get_parameter(weight_name)
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, f.get_tensor(weight_name))
