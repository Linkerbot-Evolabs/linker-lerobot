#!/usr/bin/env python

# Adapted from MINT-SJTU/Evo-RL (Apache-2.0).
# Uses Linker LeRobot training/checkpoint primitives.

import logging
import time
from pprint import pformat

import torch
from accelerate import Accelerator
from termcolor import colored

from lerobot.configs import parser
from lerobot.configs.value_train import ValueTrainPipelineConfig
from lerobot.datasets.factory import make_dataset
from lerobot.optim.factory import make_optimizer_and_scheduler
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.processor import RenameObservationsProcessorStep
from lerobot.rl.wandb_utils import WandBLogger
from lerobot.scripts.lerobot_train import update_policy
from lerobot.utils.logging_utils import AverageMeter, MetricsTracker
from lerobot.utils.random_utils import set_seed
from lerobot.utils.train_utils import (
    get_step_checkpoint_dir,
    load_training_state,
    save_checkpoint,
    update_last_checkpoint,
)
from lerobot.utils.utils import cycle, format_big_number, has_method, init_logging
from lerobot.values.annotations import validate_recap_dataset


@parser.wrap()
def value_train(
    cfg: ValueTrainPipelineConfig,
    accelerator: Accelerator | None = None,
):
    cfg.validate()
    if cfg.dataset.streaming:
        raise ValueError("RECAP value targets require a complete, indexed dataset; streaming is unsupported.")
    if cfg.value.push_to_hub:
        raise ValueError(
            "Value training saves locally; publish checkpoints separately when explicitly intended."
        )
    if getattr(cfg, "peft", None) is not None:
        raise ValueError("Value-model PEFT is not implemented; use freeze_backbone or full fine-tuning.")
    if cfg.batch_size <= 0 or cfg.steps <= 0 or cfg.num_workers < 0 or cfg.save_freq <= 0:
        raise ValueError("batch_size, steps and save_freq must be positive; num_workers must be nonnegative.")

    if accelerator is None:
        from accelerate.utils import DistributedDataParallelKwargs

        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)
        force_cpu = cfg.value.device == "cpu"
        accelerator = Accelerator(
            step_scheduler_with_optimizer=False,
            kwargs_handlers=[ddp_kwargs],
            cpu=force_cpu,
        )

    init_logging(accelerator=accelerator)
    is_main_process = accelerator.is_main_process

    if is_main_process:
        logging.info(pformat(cfg.to_dict()))

    wandb_logger = WandBLogger(cfg) if is_main_process and cfg.wandb.enable else None
    if wandb_logger is None and is_main_process:
        logging.info(colored("Logs will be saved locally.", "yellow", attrs=["bold"]))

    if cfg.seed is not None:
        set_seed(cfg.seed, accelerator=accelerator)

    device = accelerator.device
    cfg.value.device = str(device)

    if is_main_process:
        logging.info("Creating dataset")
        dataset = make_dataset(cfg)

    accelerator.wait_for_everyone()

    if not is_main_process:
        dataset = make_dataset(cfg)

    validate_recap_dataset(dataset)
    if not len(dataset):
        raise ValueError("Dataset has no frames.")

    if is_main_process:
        logging.info("Creating value model")
    value_model = make_policy(
        cfg=cfg.value,
        ds_meta=dataset.meta,
        rename_map=cfg.rename_map,
    )

    value_target_raw_batch_hook = None
    if has_method(value_model, "build_training_raw_batch_hook"):
        value_target_raw_batch_hook = value_model.build_training_raw_batch_hook(
            dataset=dataset,
            targets_cfg=cfg.targets,
            reward_cfg=cfg.reward,
        )
        cfg.reward = value_model.config.reward
        if is_main_process:
            logging.info("Using value model raw-batch hook for target construction.")
    elif is_main_process:
        logging.info("Value model does not define a raw-batch hook; using dataset targets as-is.")

    accelerator.wait_for_everyone()

    processor_kwargs = {}
    postprocessor_kwargs = {}
    if (cfg.value.pretrained_path and not cfg.resume) or not cfg.value.pretrained_path:
        processor_kwargs["dataset_stats"] = dataset.meta.stats

    if cfg.value.pretrained_path is not None:
        processor_kwargs["preprocessor_overrides"] = {
            "device_processor": {"device": str(device)},
        }
        # Resume must retain the checkpoint's state-to-token mapping. Fresh
        # fine-tuning may deliberately adapt statistics to a new dataset.
        if not cfg.resume and cfg.value.mode != "vision_only":
            processor_kwargs["preprocessor_overrides"]["normalizer_processor"] = {
                "stats": dataset.meta.stats,
                "features": {**(cfg.value.input_features or {}), **(cfg.value.output_features or {})},
                "norm_map": cfg.value.normalization_mapping,
            }
        if cfg.rename_map:
            processor_kwargs["preprocessor_overrides"]["rename_observations_processor"] = {
                "rename_map": cfg.rename_map
            }
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg.value,
        pretrained_path=cfg.value.pretrained_path,
        **processor_kwargs,
        **postprocessor_kwargs,
    )

    if cfg.value.pretrained_path is None and cfg.rename_map:
        for processor_step in preprocessor.steps:
            if isinstance(processor_step, RenameObservationsProcessorStep):
                processor_step.rename_map = dict(cfg.rename_map)

    if is_main_process:
        logging.info("Creating optimizer and scheduler")
    optimizer, lr_scheduler = make_optimizer_and_scheduler(cfg, value_model)

    step = 0
    if cfg.resume:
        if cfg.checkpoint_path is None:
            raise ValueError("'checkpoint_path' is missing while resume=true.")
        step, optimizer, lr_scheduler = load_training_state(cfg.checkpoint_path, optimizer, lr_scheduler)

    num_learnable_params = sum(p.numel() for p in value_model.parameters() if p.requires_grad)
    num_total_params = sum(p.numel() for p in value_model.parameters())

    if is_main_process:
        logging.info(colored("Output dir:", "yellow", attrs=["bold"]) + f" {cfg.output_dir}")
        logging.info(f"{cfg.steps=} ({format_big_number(cfg.steps)})")
        logging.info(f"{dataset.num_frames=} ({format_big_number(dataset.num_frames)})")
        logging.info(f"{dataset.num_episodes=}")
        num_processes = accelerator.num_processes
        effective_bs = cfg.batch_size * num_processes
        logging.info(f"Effective batch size: {cfg.batch_size} x {num_processes} = {effective_bs}")
        logging.info(f"{num_learnable_params=} ({format_big_number(num_learnable_params)})")
        logging.info(f"{num_total_params=} ({format_big_number(num_total_params)})")

    dataloader = torch.utils.data.DataLoader(
        dataset,
        num_workers=cfg.num_workers,
        batch_size=cfg.batch_size,
        shuffle=not cfg.dataset.streaming,
        sampler=None,
        pin_memory=device.type == "cuda",
        drop_last=False,
        prefetch_factor=2 if cfg.num_workers > 0 else None,
    )

    accelerator.wait_for_everyone()
    value_model, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        value_model, optimizer, dataloader, lr_scheduler
    )
    dl_iter = cycle(dataloader)

    value_model.train()

    train_metrics = {
        "loss": AverageMeter("loss", ":.3f"),
        "grad_norm": AverageMeter("grdn", ":.3f"),
        "lr": AverageMeter("lr", ":0.1e"),
        "update_s": AverageMeter("updt_s", ":.3f"),
        "dataloading_s": AverageMeter("data_s", ":.3f"),
    }
    if torch.cuda.is_available():
        train_metrics["gpu_mem_gb"] = AverageMeter("mem_gb", ":.2f", reduction="max")

    effective_batch_size = cfg.batch_size * accelerator.num_processes
    train_tracker = MetricsTracker(
        effective_batch_size,
        dataset.num_frames,
        dataset.num_episodes,
        train_metrics,
        initial_step=step,
        accelerator=accelerator,
    )

    if is_main_process:
        logging.info(
            f"Start value training on a fixed dataset, with effective batch size: {effective_batch_size}"
        )

    logged_first_prompt = False

    for _ in range(step, cfg.steps):
        start_time = time.perf_counter()
        batch = next(dl_iter)
        if value_target_raw_batch_hook is not None:
            batch = value_target_raw_batch_hook(batch, step)
        batch = preprocessor(batch)

        if is_main_process and not logged_first_prompt and cfg.value.task_field in batch:
            task_batch = batch[cfg.value.task_field]
            if isinstance(task_batch, str):
                first_prompt = task_batch
            elif len(task_batch) > 0:
                first_prompt = task_batch[0]
            else:
                first_prompt = None
            if first_prompt is not None:
                logging.info("First value prompt:\n%s", first_prompt)
                logged_first_prompt = True

        train_tracker.dataloading_s = time.perf_counter() - start_time

        train_tracker, output_dict = update_policy(
            train_tracker,
            value_model,
            batch,
            optimizer,
            cfg.optimizer.grad_clip_norm,
            accelerator=accelerator,
            lr_scheduler=lr_scheduler,
        )

        step += 1
        train_tracker.step()
        is_log_step = cfg.log_freq > 0 and step % cfg.log_freq == 0 and is_main_process
        is_saving_step = step % cfg.save_freq == 0 or step == cfg.steps

        if is_log_step:
            logging.info(train_tracker)
            if wandb_logger:
                wandb_log_dict = train_tracker.to_dict()
                if output_dict:
                    wandb_log_dict.update(output_dict)
                wandb_logger.log_dict(wandb_log_dict, step)
            train_tracker.reset_averages()

        if cfg.save_checkpoint and is_saving_step:
            if is_main_process:
                logging.info(f"Checkpoint value model after step {step}")
                checkpoint_dir = get_step_checkpoint_dir(cfg.output_dir, cfg.steps, step)
                save_checkpoint(
                    checkpoint_dir=checkpoint_dir,
                    step=step,
                    cfg=cfg,
                    policy=accelerator.unwrap_model(value_model),
                    optimizer=optimizer,
                    scheduler=lr_scheduler,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                )
                update_last_checkpoint(checkpoint_dir)
                if wandb_logger:
                    wandb_logger.log_policy(checkpoint_dir)

            accelerator.wait_for_everyone()

    if is_main_process:
        logging.info("End of value training")

    accelerator.wait_for_everyone()
    accelerator.end_training()


def main():
    value_train()


if __name__ == "__main__":
    main()
