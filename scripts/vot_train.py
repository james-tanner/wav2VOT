import os
import sys
import pandas as pd

from argparse import ArgumentParser
from pathlib import Path
from shutil import rmtree
from sklearn.model_selection import train_test_split

from model.collator import Wav2VOTDataCollator
from model.classifier import Wav2VOT
from model.data import Wav2VOTDataset
from model.eval import make_compute_metrics, BEST_METRICS, DEFAULT_BEST_METRIC, DEFAULT_SEQUENCE_WEIGHT, BOUNDARY_ERROR_CAP
from model.utils import get_input_data
from model.trainer import Wav2VOTTrainer, LOSS_TYPES, DEFAULT_LOSS, DEFAULT_CRF_WEIGHT, NUM_LABELS, loss_for_config
from transformers import Wav2Vec2Config, TrainingArguments

DEFAULT_TEST_SIZE = 0.2


def get_train_eval(input_path, eval_csv = None, test_size = None):
    data_fpath, data_csv = get_input_data(input_path)

    if eval_csv is None:
        test_size = DEFAULT_TEST_SIZE if test_size is None else test_size
        dataset = pd.read_csv(data_fpath.joinpath(data_csv))

        ## split into training and test datasets
        train_df, eval_df = train_test_split(dataset, test_size = test_size, random_state = 42)

        ## write train/test to csv
        train_fpath = data_fpath.joinpath("train").with_suffix(".csv")
        eval_fpath = data_fpath.joinpath("eval").with_suffix(".csv")
        train_df.to_csv(train_fpath, index = False)
        eval_df.to_csv(eval_fpath, index = False)
        print(f"Split {data_fpath.joinpath(data_csv)} into {train_fpath} and {eval_fpath} (test_size = {test_size})")
        return train_fpath, eval_fpath

    if test_size is not None:
        raise ValueError("--test_size has no effect with --eval_csv (the given train/eval sets are used as-is)")

    train_fpath = data_fpath.joinpath(data_csv)
    eval_fpath = Path(eval_csv)
    for name, fpath in (("training", train_fpath), ("eval", eval_fpath)):
        if not fpath.is_file():
            raise ValueError(f"The {name} CSV {fpath} does not exist")
        if not fpath.parent.joinpath("wavs").is_dir():
            raise ValueError(f"No wavs/ folder next to the {name} CSV {fpath} (clips are read from there)")

    ## eval tokens must not also be training tokens
    train_ids = set(pd.read_csv(train_fpath, usecols = ["obs_id"], dtype = {"obs_id": str})["obs_id"])
    eval_ids = set(pd.read_csv(eval_fpath, usecols = ["obs_id"], dtype = {"obs_id": str})["obs_id"])
    overlap = train_ids & eval_ids
    if overlap:
        raise ValueError(f"{len(overlap)} tokens are in both the training and eval CSVs, e.g. {sorted(overlap)[:3]}")

    print(f"Using the given training ({train_fpath}) and eval ({eval_fpath}) sets (no split)")
    return train_fpath, eval_fpath



def lenition_summary(csv_path):
    data = pd.read_csv(csv_path)
    summary = {"path": csv_path, "n": len(data), "has_column": "lenition" in data.columns,
               "near_misses": [c for c in data.columns if "len" in c.lower() and c != "lenition"]}
    if summary["has_column"]:
        values = data["lenition"]
        summary["lenited"] = int((values == 1).sum())
        summary["plain"] = int((values == 0).sum())
        summary["missing"] = int(values.isna().sum())
        other = values[values.notna() & (values != 0) & (values != 1)]
        summary["other"] = len(other)
        summary["other_examples"] = list(pd.unique(other))[:5]
    return summary


def lenition_problems(summary):
    if not summary["has_column"]:
        hint = f" (similar columns: {', '.join(summary['near_misses'])}; rename to 'lenition'?)" if summary["near_misses"] else ""
        return [f"no 'lenition' column, so every token is treated as a plain stop{hint}"]
    problems = []
    if summary["other"] or summary["missing"]:
        problems.append(f"{summary['other'] + summary['missing']} tokens have lenition values other than 0/1 "
                        f"(e.g. {summary['other_examples'] or ['blank']}), which are treated as plain stops")
    if summary["lenited"] == 0 or summary["plain"] == 0:
        only = "plain" if summary["lenited"] == 0 else "lenited"
        problems.append(f"all labelled tokens are {only}")
    return problems


def describe_lenition(name, summary):
    if not summary["has_column"]:
        return f"  {name}: {summary['n']} tokens, no lenition column"
    extra = "".join(f", {summary[k]} {k}" for k in ("missing", "other") if summary[k])
    return f"  {name}: {summary['lenited']} lenited, {summary['plain']} plain{extra} ({summary['n']} tokens)"


def check_lenition(train_fpath, eval_fpath, ignore = False, interactive = None):
    train, eval_ = lenition_summary(train_fpath), lenition_summary(eval_fpath)
    print("Lenition labels:")
    print(describe_lenition("train", train))
    print(describe_lenition("eval", eval_))

    for problem in lenition_problems(eval_):
        print(f"WARNING (eval set): {problem}")

    train_problems = lenition_problems(train)
    if not train_problems:
        return True
    for problem in train_problems:
        print(f"WARNING (training set): {problem}")
    if ignore:
        print("Continuing (--ignore_lenition_check)")
        return True

    interactive = sys.stdin.isatty() if interactive is None else interactive
    if not interactive:
        print("Stopping: fix the lenition labels, or rerun with --ignore_lenition_check if this is intended "
              "(e.g. data without lenition annotation)")
        return False
    try:
        answer = input("Continue anyway? [y/N] ")
    except EOFError:
        answer = ""
    return answer.strip().lower() in ("y", "yes")


def resolve_loss(loss = None, base_model = None):
    if loss is not None:
        return loss
    if base_model is None:
        return DEFAULT_LOSS
    ## reads only the base model's config.json
    return loss_for_config(Wav2Vec2Config.from_pretrained(base_model))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("input_dir", type = Path, help = "Training data: a dataset folder (uses its data.csv) or a CSV. Split into train/eval unless --eval_csv is given, in which case it is used as the training set as-is")
    parser.add_argument("output_path", type = Path, help = "Path to write model checkpoints")
    parser.add_argument("--eval_csv", type = Path, default = None, help = "Eval set CSV; if given, no split is made (default: None)")
    parser.add_argument("--base_model", type = Path, nargs = "?", default = None, help = "Path to base model (default: None)")
    parser.add_argument("--test_size", "-t", type = float, nargs = "?", default = None, help = f"Proportion of data used for eval when splitting (default: {DEFAULT_TEST_SIZE})")
    parser.add_argument("--num_jobs", "-j", type = int, nargs = "?", default = 16, help = "Number of data loading jobs (default: 64)")
    parser.add_argument("--batch_size", "-b", type = int, nargs = "?", default = 64, help = "Training/eval batch size (default: 64)")
    parser.add_argument("--num_epochs", "-n", type = int, nargs = "?", default = 10, help = "Number of epochs to use for training (default: 10)")
    parser.add_argument("--learning_rate", "-l", type = float, nargs = "?", default = 1e-4, help = "Initial learning rate (default: 1e-4)")
    parser.add_argument("--eval_steps", "-e", type = int, nargs = "?", default = 200, help = "Number of steps between eval (default: 200)")
    parser.add_argument("--save_steps", "-s", type = int, nargs = "?", default = 200, help = "Number of steps between save (default: 200)")
    parser.add_argument("--metrics_path", "-m", type = str, nargs = "?", help = "Path to a local copy of HuggingFace Evaluate library if using offline (default: None)")
    parser.add_argument("--use_comet", action = "store_true", help = "Use comet.ml for tracking training metrics (default: False)")
    parser.add_argument("--use_cpu", action = "store_true", help = "Use CPU for training (default: False)")
    parser.add_argument("--clean", action = "store_true", help = "Clean model output directory (default: False)")
    parser.add_argument("--loss", choices = LOSS_TYPES, default = None, help = f"Training loss: ce_crf (framewise cross-entropy + grammar CRF) or ce_ctc (framewise cross-entropy + CTC, as for the published models) (default: {DEFAULT_LOSS} for a new model; the base model's own loss when finetuning)")
    parser.add_argument("--crf_weight", type = float, default = None, help = f"ce_crf only: weight of the CRF loss (default: {DEFAULT_CRF_WEIGHT})")
    parser.add_argument("--ignore_lenition_check", action = "store_true", help = "Continue without asking when the training data has no usable lenition labels (default: False)")
    parser.add_argument("--best_metric", choices = list(BEST_METRICS), default = DEFAULT_BEST_METRIC, help = f"Eval metric for choosing the best checkpoint: selection_score (boundary_mae + sequence_weight * sequence_error), boundary_mae (decoded boundary error, ~ms), sequence_error (%% of tokens with the wrong decoded sequence) or framewise_f1 (as for the published models) (default: {DEFAULT_BEST_METRIC})")
    parser.add_argument("--sequence_weight", type = float, default = DEFAULT_SEQUENCE_WEIGHT, help = f"Weight of sequence_error (in %%) in selection_score: ms of boundary error per percentage point (default: {DEFAULT_SEQUENCE_WEIGHT})")
    args = parser.parse_args()

    ## check loss options before anything is cleaned or loaded
    try:
        loss = resolve_loss(args.loss, args.base_model)
    except (ValueError, OSError) as e:
        parser.error(str(e))
    if args.crf_weight is not None and loss != "ce_crf":
        parser.error(f"--crf_weight only applies to the ce_crf loss (the loss here is {loss})")
    crf_weight = DEFAULT_CRF_WEIGHT if args.crf_weight is None else args.crf_weight
    print(f"Training loss: {loss}")
    print(f"Best checkpoint chosen by: eval_{args.best_metric} ({'higher' if BEST_METRICS[args.best_metric] else 'lower'} is better)")

    ## train/eval sets: given, or split from the input data
    ## (checked before anything is cleaned, so stopping here deletes nothing)
    try:
        train_fpath, eval_fpath = get_train_eval(args.input_dir, args.eval_csv, args.test_size)
    except ValueError as e:
        parser.error(str(e))

    ## lenition labels: counts, and a check that they will train as intended
    if not check_lenition(train_fpath, eval_fpath, ignore = args.ignore_lenition_check):
        sys.exit(1)

    if args.clean:
        print(f"Cleaning model output directory ({args.output_path})")
        try:
            rmtree(args.output_path)
        except FileNotFoundError:
            pass

    ## set the device value
    if args.use_cpu:
        device = "cpu"
    else:
        device = "cuda"
    print(f"Using CPU for training: {args.use_cpu}")

    if args.use_comet:
        import comet_ml
        os.environ['COMET_LOG_ASSETS'] = 'True'
        comet_ml.login(project_name='vot-align')
        training_report = "comet_ml"
    else:
        training_report = "none"

    ## reload from csv
    train_dataset = Wav2VOTDataset(train_fpath, sampling_rate = 16000)
    eval_dataset = Wav2VOTDataset(eval_fpath, sampling_rate = 16000)

    ## load from model checkpoint if supplied
    if args.base_model is not None:
        print(f"Loading model from {args.base_model}")
        model = Wav2VOT.from_pretrained(args.base_model).to(device)

        ## the base model's output classes must match the loss
        if model.config.num_labels != NUM_LABELS[loss]:
            parser.error(f"The base model has {model.config.num_labels} output classes, but the {loss} loss "
                         f"needs {NUM_LABELS[loss]}")
        model.config.loss_type = loss
        model.config.crf_weight = crf_weight if loss == "ce_crf" else None
    else:
        print(f"No model supplied -- initialising new model (loss = {loss})")
        ## set up config for wav2vec
        ## especially convolution/FE size
        conf = Wav2Vec2Config(
            conv_dim = (512, 512, 512, 512),
            conv_stride = (2, 2, 2, 2),
            conv_kernel = (5, 5, 5, 5),
            ## 4 labels (+ CTC blank token for ce_ctc)
            num_labels = NUM_LABELS[loss],
            mask_time_prob = 0.0,
            mask_feature_prob = 0.0,
            pad_token_id = -100,
            ## recorded in the saved config.json
            loss_type = loss,
            crf_weight = crf_weight if loss == "ce_crf" else None
        )

        ## initialise model with config
        model = Wav2VOT(
            conf
        )

    ## load data collator
    data_collator = Wav2VOTDataCollator(
        label_padding_value = -100
    )

    print(f"Training dataset size:\t{len(train_dataset)}")
    print(f"Eval dataset size:\t{len(eval_dataset)}")

    training_args = TrainingArguments(
        output_dir = args.output_path,
        group_by_length = False,
        per_device_train_batch_size = args.batch_size,
        per_device_eval_batch_size = args.batch_size,
        eval_strategy = "steps",
        num_train_epochs = args.num_epochs,
        gradient_checkpointing = True,
        gradient_accumulation_steps = 4,
        lr_scheduler_type = "linear",
        save_steps = args.save_steps,
        eval_steps = args.eval_steps,
        logging_steps = 1,
        learning_rate = 1e-5,
        warmup_ratio = 0.1,
        save_strategy = "best",
        metric_for_best_model = f"eval_{args.best_metric}",
        greater_is_better = BEST_METRICS[args.best_metric],
        length_column_name = None,
        save_total_limit = 1,
        use_cpu = args.use_cpu,
        report_to = training_report
    )

    trainer = Wav2VOTTrainer(
        model = model,
        data_collator = data_collator,
        args = training_args,
        compute_metrics = make_compute_metrics(sequence_weight = args.sequence_weight, cap = BOUNDARY_ERROR_CAP),
        loss_type = loss,
        crf_weight = crf_weight,
        train_dataset = train_dataset,
        eval_dataset = eval_dataset
    )

    print("Beginning training")
    trainer.train()
