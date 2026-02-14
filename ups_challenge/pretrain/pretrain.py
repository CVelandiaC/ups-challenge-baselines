"""Wav2Vec2 continued pretraining with WebDataset streaming.

Simplified single-GPU training script. Uses the UPS Challenge WebDataset
pipeline for data loading and splits shard URLs into train/eval sets.

"""

import argparse
import os
from dataclasses import dataclass

import torch
import wandb
from torch.utils.data import DataLoader
from tqdm import tqdm

from huggingface_hub import HfApi
from transformers import (
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForPreTraining,
    get_scheduler,
    set_seed,
)
from transformers.models.wav2vec2.modeling_wav2vec2 import (
    _compute_mask_indices,
    _sample_negative_indices,
)

from ups_challenge.dataloaders.urls import build_urls
from ups_challenge.pretrain.dataloader import build_streaming_dataset, split_urls


@dataclass
class DataCollatorForWav2Vec2Pretraining:
    """Normalizes raw waveforms via the feature extractor, pads to equal
    length, and prepares mask_time_indices / sampled_negative_indices for
    Wav2Vec2ForPreTraining."""

    model: Wav2Vec2ForPreTraining
    feature_extractor: Wav2Vec2FeatureExtractor
    padding: str = "longest"
    pad_to_multiple_of: int | None = None
    mask_time_prob: float = 0.65
    mask_time_length: int = 10

    def __call__(self, raw_waveforms):
        raw_waveforms = [w for w in raw_waveforms if w is not None]
        if not raw_waveforms:
            return None

        batch = self.feature_extractor(
            raw_waveforms,
            sampling_rate=self.feature_extractor.sampling_rate,
            padding=self.padding,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )

        device = batch["input_values"].device
        batch_size = batch["input_values"].shape[0]

        # compute the output length of the convolutional layers
        mask_indices_seq_length = self.model._get_feat_extract_output_lengths(
            batch["input_values"].shape[-1]
        )
        mask_indices_seq_length = int(mask_indices_seq_length)

        # make sure that no loss is computed on padded inputs
        if batch.get("attention_mask") is not None:
            batch["sub_attention_mask"] = self.model._get_feature_vector_attention_mask(
                mask_indices_seq_length, batch["attention_mask"]
            )

        features_shape = (batch_size, mask_indices_seq_length)

        # sample indices for (spans of) randomly masked vectors
        mask_time_indices = _compute_mask_indices(
            features_shape,
            self.mask_time_prob,
            self.mask_time_length,
            attention_mask=batch.get("sub_attention_mask"),
        )
        # sample indices for distractors
        sampled_negative_indices = _sample_negative_indices(
            features_shape,
            self.model.config.num_negatives,
            mask_time_indices=mask_time_indices,
        )

        batch["mask_time_indices"] = torch.tensor(
            mask_time_indices, dtype=torch.long, device=device
        )
        batch["sampled_negative_indices"] = torch.tensor(
            sampled_negative_indices, dtype=torch.long, device=device
        )
        return batch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def multiply_grads(params, c):
    """Scale every non-None gradient in *params* by the scalar *c*."""
    for p in params:
        if p.grad is not None:
            p.grad.data.mul_(c)


def get_grad_norm(params, scale=1):
    """Compute grad norm given a gradient scale."""
    total_norm = 0.0
    for p in params:
        if p.grad is not None:
            param_norm = (p.grad.detach().data / scale).norm(2)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm**0.5
    return total_norm


def save_checkpoint(
    model, feature_extractor, output_dir, step, hub_repo_id=None, hf_token=None
):
    path = os.path.join(output_dir, f"checkpoint-{step}")
    os.makedirs(path, exist_ok=True)
    model.save_pretrained(path)
    feature_extractor.save_pretrained(path)
    print(f"\nSaved checkpoint -> {path}")

    if hub_repo_id:
        api = HfApi()
        api.upload_folder(
            folder_path=path,
            repo_id=hub_repo_id,
            repo_type="model",
            commit_message=f"checkpoint-{step}",
            token=hf_token,
        )
        print(f"Pushed to https://huggingface.co/{hub_repo_id}")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate(model, eval_loader, device, run, fp16=False):
    model.eval()
    total_loss = 0.0
    total_contrastive = 0.0
    total_diversity = 0.0
    num_losses = 0

    with torch.no_grad():
        for batch in eval_loader:
            if batch is None:
                continue
            batch = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            batch.pop("sub_attention_mask", None)

            with torch.amp.autocast("cuda", enabled=fp16):
                outputs = model(**batch)

            n = batch["mask_time_indices"].sum().item()
            total_loss += outputs.loss.item() * n
            total_contrastive += outputs.contrastive_loss.item() * n
            total_diversity += outputs.diversity_loss.item() * n
            num_losses += n

    if num_losses == 0:
        return float("inf")

    avg = total_loss / num_losses
    contrastive_loss = total_contrastive / num_losses
    diversity_loss = total_diversity / num_losses
    if run:
        run.log(
            {
                "val_loss": avg,
                "val_contrastive_loss": contrastive_loss,
                "val_diversity_loss": diversity_loss,
                "val_num_losses": num_losses,
            }
        )
    print(
        f"  val_loss={avg:.4f}  "
        f"contrastive={total_contrastive / num_losses:.4f}  "
        f"diversity={total_diversity / num_losses:.4f}"
    )
    return avg


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train(args):
    set_seed(args.seed)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"Device: {device} (Apple Silicon GPU)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Device: {device}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print(f"Device: {device} (CPU only)")

    # ---- model --------------------------------------------------------
    print(f"Loading model: {args.model_name_or_path}")
    model = Wav2Vec2ForPreTraining.from_pretrained(args.model_name_or_path)
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
        args.model_name_or_path
    )

    if not model.config.do_stable_layer_norm:
        print(
            "WARNING: model does not use stable layer norm – "
            "pretraining quality may be suboptimal."
        )

    hf_token = args.hf_token or os.getenv("HF_TOKEN")

    # ---- hub ----------------------------------------------------------
    hub_repo_id = None
    if args.push_to_hub:
        api = HfApi()
        repo = api.create_repo(
            args.hub_repo_id or os.path.basename(args.output_dir),
            exist_ok=True,
            token=hf_token,
        )
        hub_repo_id = repo.repo_id
        print(f"Hub repo: https://huggingface.co/{hub_repo_id}")

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.to(device)

    run = None
    if args.use_wandb:
        run = wandb.init(
            entity=args.wandb_entity,
            project=args.wandb_project,
            config=vars(args),
        )

    # ---- data ---------------------------------------------------------
    print("Building URLs...")
    all_urls = build_urls(
        langs=args.langs or [],
        index_path=args.index_path,
        hf_token=hf_token,
    )
    train_urls, eval_urls = split_urls(
        all_urls, eval_fraction=args.eval_fraction, seed=args.seed
    )
    print(f"Shards -> train: {len(train_urls)}, eval: {len(eval_urls)}")

    train_dataset = build_streaming_dataset(
        train_urls,
        chunk_sec=args.max_duration_in_seconds,
        target_sr=feature_extractor.sampling_rate,
        max_samples=args.max_samples_per_epoch,
        shuffle_shards=True,
    )
    eval_dataset = build_streaming_dataset(
        eval_urls,
        chunk_sec=args.max_duration_in_seconds,
        target_sr=feature_extractor.sampling_rate,
        max_samples=args.max_eval_samples,
        shuffle_shards=False,
    )

    data_collator = DataCollatorForWav2Vec2Pretraining(
        model=model,
        feature_extractor=feature_extractor,
        pad_to_multiple_of=args.pad_to_multiple_of,
        mask_time_prob=args.mask_time_prob,
        mask_time_length=args.mask_time_length,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        collate_fn=data_collator,
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        num_workers=0,
        collate_fn=data_collator,
    )

    # ---- optimiser & scheduler ----------------------------------------
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_epsilon,
        weight_decay=args.weight_decay,
    )
    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=args.num_warmup_steps,
        num_training_steps=args.max_train_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16 and device.type == "cuda")

    # ---- training loop ------------------------------------------------
    effective_batch = args.batch_size * args.gradient_accumulation_steps
    print(
        f"\nTraining for {args.max_train_steps} optimisation steps  "
        f"(batch {args.batch_size} x accum {args.gradient_accumulation_steps} "
        f"= effective {effective_batch})"
    )

    model.train()
    completed_steps = 0
    gumbel_temperature = args.max_gumbel_temperature
    accumulated_num_losses = 0

    for epoch in range(args.num_epochs):
        progress = tqdm(
            total=args.max_train_steps, desc=f"Epoch {epoch + 1}/{args.num_epochs}"
        )
        for step, batch in enumerate(train_loader):
            if batch is None:
                continue

            batch = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            num_losses = batch["mask_time_indices"].sum()
            batch.pop("sub_attention_mask", None)

            # ---- forward + backward ----
            with torch.amp.autocast("cuda", enabled=args.fp16):
                outputs = model(**batch)
                loss = outputs.loss

            scaler.scale(loss).backward()
            accumulated_num_losses += num_losses.item()

            # ---- optimiser step ----
            if (step + 1) % args.gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)

                if accumulated_num_losses > 0:
                    multiply_grads(model.parameters(), 1.0 / accumulated_num_losses)

                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                lr_scheduler.step()
                accumulated_num_losses = 0

                # gumbel temperature decay
                gumbel_temperature = max(
                    args.max_gumbel_temperature
                    * args.gumbel_temperature_decay**completed_steps,
                    args.min_gumbel_temperature,
                )
                model.set_gumbel_temperature(gumbel_temperature)

                completed_steps += 1
                progress.update(1)

                scale = scaler._scale.item()
                grad_norm = get_grad_norm(model.parameters(), scale)

                # ---- logging ----
                if completed_steps % args.logging_steps == 0:
                    train_logs = {
                        "loss": outputs.loss.item(),
                        "c_loss": outputs.contrastive_loss.item(),
                        "d_loss": outputs.diversity_loss.item(),
                        "ppl": outputs.codevector_perplexity.item(),
                        "lr": optimizer.param_groups[0]["lr"],
                        "temp": gumbel_temperature,
                        "grad_norm": grad_norm,
                    }
                    progress.set_postfix(train_logs)
                    if args.use_wandb:
                        run.log(train_logs)

                # ---- evaluate ----
                if completed_steps % args.eval_steps == 0:
                    print(f"\n--- Eval @ step {completed_steps} ---")
                    evaluate(model, eval_loader, device, run, fp16=args.fp16)
                    model.train()

                # ---- checkpoint ----
                if args.output_dir and completed_steps % args.saving_steps == 0:
                    save_checkpoint(
                        model,
                        feature_extractor,
                        args.output_dir,
                        completed_steps,
                        hub_repo_id=hub_repo_id,
                        hf_token=hf_token,
                    )

                if completed_steps >= args.max_train_steps:
                    break

        if completed_steps >= args.max_train_steps:
            break

        print(f"\n--- End of epoch {epoch + 1} ---")
        evaluate(model, eval_loader, device, run, fp16=args.fp16)
        model.train()

    progress.close()
    if args.use_wandb:
        run.finish()

    if args.output_dir:
        save_checkpoint(
            model,
            feature_extractor,
            args.output_dir,
            completed_steps,
            hub_repo_id=hub_repo_id,
            hf_token=hf_token,
        )
    print("Training complete!")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(
        description="Wav2Vec2 continued pretraining with WebDataset streaming"
    )

    # Model
    p.add_argument("--model_name_or_path", type=str, required=True)
    p.add_argument("--output_dir", type=str, default=None)

    # Data
    p.add_argument(
        "--langs",
        type=str,
        nargs="*",
        default=None,
        help="Language codes to filter shards (omit for all languages)",
    )
    p.add_argument("--index_path", type=str, default="./data/lid_index.pkl")
    p.add_argument("--hf_token", type=str, default=None)
    p.add_argument("--eval_fraction", type=float, default=0.1)
    p.add_argument("--max_duration_in_seconds", type=float, default=5.0)
    p.add_argument("--max_samples_per_epoch", type=int, default=None)
    p.add_argument("--max_eval_samples", type=int, default=500)

    # Training
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--gradient_accumulation_steps", type=int, default=4)
    p.add_argument("--gradient_checkpointing", action="store_true")
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--learning_rate", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--adam_beta1", type=float, default=0.9)
    p.add_argument("--adam_beta2", type=float, default=0.98)
    p.add_argument("--adam_epsilon", type=float, default=1e-6)
    p.add_argument("--lr_scheduler_type", type=str, default="linear")
    p.add_argument("--num_warmup_steps", type=int, default=500)
    p.add_argument("--max_train_steps", type=int, default=10000)
    p.add_argument(
        "--num_epochs",
        type=int,
        default=100,
        help="Upper bound; training stops at max_train_steps regardless",
    )

    # Wav2Vec2 masking / quantisation
    p.add_argument("--mask_time_prob", type=float, default=0.65)
    p.add_argument("--mask_time_length", type=int, default=10)
    p.add_argument("--pad_to_multiple_of", type=int, default=None)
    p.add_argument("--max_gumbel_temperature", type=float, default=2.0)
    p.add_argument("--min_gumbel_temperature", type=float, default=0.5)
    p.add_argument("--gumbel_temperature_decay", type=float, default=0.999995)

    # Hub
    p.add_argument("--push_to_hub", action="store_true")
    p.add_argument(
        "--hub_repo_id",
        type=str,
        default=None,
        help="HF Hub repo id (default: output_dir basename)",
    )

    # Logging / checkpointing
    p.add_argument("--use_wandb", action="store_true")
    p.add_argument("--wandb_entity", type=str, default=None)
    p.add_argument("--wandb_project", type=str, default=None)
    p.add_argument("--logging_steps", type=int, default=50)
    p.add_argument("--eval_steps", type=int, default=1000)
    p.add_argument("--saving_steps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)

    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
