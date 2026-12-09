import json
import torch.nn as nn
import torch
import os

from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    HfArgumentParser,
    set_seed,
)

from eval import Metrics
from trainer import ToxicTrainer
from data.implicit_dataset import ImplicitDataset, ImplicitReasoningDataset, ImplicitCollator
from data.sbic_dataset import SBICDataset, SBICReasoningDataset, SBICCollator, SBICgiven
from options import ModelArguments, DataTrainingArguments, TrainingArguments


def main():
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # [DCM-NLP] wandb chỉ bật khi --report_to wandb (bản gốc gọi data_args.entity -> AttributeError)
    if "wandb" in (training_args.report_to or []):
        import wandb
        wandb.init(project=data_args.tasks,
                   entity=data_args.wandb_entity,
                   group=data_args.wandb_group,
                   name=data_args.wandb_name)
    
    # set seed
    set_seed(training_args.seed)
    
    model = AutoModelForSeq2SeqLM.from_pretrained(model_args.model_name_or_path, resume_download=True)
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)

    metrics = Metrics(tokenizer, training_args.output_dir, False)  # [DCM-NLP] zero_shot_test không tồn tại trong options.py
        
    if data_args.tasks == "implicit":
        compute_metrics = metrics.compute_implicit_metrics
        
        if data_args.reasoning:
            implicit_dataset = ImplicitReasoningDataset
        else:
            implicit_dataset = ImplicitDataset
        train_dataset = implicit_dataset(data_args.train_data_file)
        valid_dataset = implicit_dataset(data_args.eval_data_file)
        test_dataset = implicit_dataset(data_args.test_data_file)
        data_collator = ImplicitCollator(tokenizer=tokenizer)
        
    elif data_args.tasks == "sbic":
        compute_metrics = metrics.compute_sbic_metrics
        if data_args.reasoning:
            SBIC_dataset = SBICReasoningDataset
            train_dataset = SBIC_dataset(data_args.train_data_file, train=True)
        else:
            SBIC_dataset = SBICDataset if not data_args.cti else SBICgiven
            train_dataset = SBIC_dataset(data_args.train_data_file)
        valid_dataset = SBIC_dataset(data_args.eval_data_file)
        test_dataset = SBIC_dataset(data_args.test_data_file)
        data_collator = SBICCollator(tokenizer=tokenizer)
    
    # [DCM-NLP] dừng êm trước giới hạn 12 giờ của Kaggle (sau khi đã lưu checkpoint epoch), lượt sau chạy tiếp
    import time
    from transformers import TrainerCallback
    class TimeLimitCallback(TrainerCallback):
        def __init__(self, hours):
            self.limit = hours * 3600; self.t0 = self.prev = time.time()
        def on_epoch_end(self, args, state, control, **kwargs):
            now = time.time(); dur = now - self.prev; self.prev = now
            if now - self.t0 + 1.15 * dur > self.limit:
                print(f"[DCM-NLP] Sắp hết giờ ({(now - self.t0)/3600:.2f} giờ): dừng sau epoch {state.epoch:.0f}, lượt sau chạy tiếp")
                control.should_training_stop = True
    max_h = float(os.environ.get("MAX_TRAIN_HOURS", "0") or 0)

    trainer = ToxicTrainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[TimeLimitCallback(max_h)] if max_h > 0 else None,  # [DCM-NLP]
    )

    # [DCM-NLP] cho phép chạy tiếp từ checkpoint khi Kaggle bị ngắt phiên
    resume = os.environ.get("RESUME_FROM_CHECKPOINT") or None
    trainer.train(resume_from_checkpoint=resume)

    # [DCM-NLP] lưu model tốt nhất (theo cls_f1 trên val) để chấm điểm lại bằng hare_eval.py
    trainer.save_model(os.path.join(training_args.output_dir, "best_model"))
    trainer.save_state()  # [DCM-NLP] lưu log_history (tốc độ, F1 val từng epoch) vào trainer_state.json

    print("Evaluate on test set")
    test_metrics = trainer.evaluate(eval_dataset=test_dataset, metric_key_prefix = 'test')
    trainer.save_metrics("test", test_metrics)
    
if __name__ == "__main__":
    main()