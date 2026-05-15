import os
import inspect
import json
import torch
from torch.utils.data.dataloader import default_collate
from collections.abc import Sequence

def builder_error_message(func):
    def wrapper(cfg, **kwargs):
        try:
            return func(cfg, **kwargs)
        except Exception as e:
            print(f"Error occurred in function '{func.__name__}'. cfg['type'] is: {cfg.get('type')}")
            print(f"Error details: {e}")
            print(f"Module {cfg.get('type')} is defined in {cls_to_path[cfg.get('type')]}.")
            quit()
    return wrapper

# class to file path mapping
cls_to_path = {}


datasets = {}
def register_dataset(name):
    def decorator(cls):
        file_path = inspect.getfile(cls)
        cls_to_path[name] = file_path
        datasets[name] = cls
        return cls
    return decorator


pipelines = {}
def register_pipeline(name):
    def decorator(cls):
        file_path = inspect.getfile(cls)
        cls_to_path[name] = file_path
        pipelines[name] = cls
        return cls
    return decorator


@builder_error_message
def build_dataset(dataset_cfg, mode):
    name = dataset_cfg['type']
    
    assert mode in ['train', 'val', 'test']
    for key in dataset_cfg['common']:
        dataset_cfg[mode][key] = dataset_cfg['common'][key]
    
    dataset = datasets[name](**dataset_cfg[mode])
    return dataset


@builder_error_message
def build_pipeline(pipeline_cfg):
    name = pipeline_cfg['type']
    pipeline_cfg.pop('type')
    pipeline = pipelines[name](**pipeline_cfg)
    return pipeline


def build_dataloader(dataset, is_training, loader_cfg):
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    sampler = torch.utils.data.distributed.DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True if is_training else False,
        drop_last=True if is_training else False,
    )

    batch_size = loader_cfg['batch_size']
    num_workers = loader_cfg['num_workers']
    assert batch_size % world_size == 0, f"batch size {batch_size} should be divided by world size {world_size}"
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size // world_size,
        collate_fn=collate,
        pin_memory=True,
        sampler=sampler,
        num_workers=num_workers,
    )
    return dataloader


def collate(batch):
    if not isinstance(batch, Sequence):
        raise TypeError(f"{batch.dtype} is not supported.")

    gpu_stack_keys = ["inputs", "masks"]

    collate_data = {}
    for key in batch[0]:
        if key in gpu_stack_keys:
            collate_data[key] = default_collate([sample[key] for sample in batch])
        else:
            collate_data[key] = [sample[key] for sample in batch]
    return collate_data

