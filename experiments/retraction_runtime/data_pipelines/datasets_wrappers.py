from . import boolq, openbookqa


def get_dataset_functions(name):
    if name == "boolq":
        return boolq.get_train_dataloader, boolq.compute_boolq_accuracy
    if name == "obqa":
        return openbookqa.get_train_dataloader, openbookqa.compute_obqa_accuracy
    raise ValueError(f"Unsupported retraction-ablation dataset: {name}")
