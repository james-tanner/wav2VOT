import csv
import torch
import librosa
import shutil
import soundfile
import numpy as np

from argparse import ArgumentParser
from itertools import repeat
from pandas import DataFrame
from pathlib import Path
from multiprocessing import Pool
from tqdm import tqdm

from model.classifier import Wav2VOT
from model.decoding import add_decoder_arguments, decoder_from_args, decoding_options_given, DEFAULT_DECODER
from model.logits_io import save_logits
from model.run_config import RunRecord
from model.utils import get_input_data, make_textgrid, plot_spectrogram_with_intervals, get_output_lengths, convert_to_intervals, make_interval_dict, correct_window_offsets
from model.data import Wav2VOTPredictionDataset

from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence

def write_predictions(batch, save_tgs, out_path):
    for i in range(len(batch['names'])):

        ## extract information from dicts
        ## (preds are already decoded frame labels)
        name = batch['names'][i]
        preds = batch['preds'][i]
        audio = batch['audios'][i]
        left_window = batch['left_windows'][i]
        start = batch['starts'][i]

        audio_duration = librosa.get_duration(y = audio, sr = 16000)
        intervals = convert_to_intervals(preds, audio_duration)
        interval_dict = make_interval_dict(intervals, name)
        interval_dict = correct_window_offsets(interval_dict, left_window, start)

        if save_tgs:
            pred_path = out_path.joinpath("preds")
            pred_path.mkdir(parents = True, exist_ok = True)

            wav_out = pred_path.joinpath(name).with_suffix(".wav")
            tg_path = pred_path.joinpath(name).with_suffix(".TextGrid")

            make_textgrid(
                intervals,
                audio_duration,
                tg_path
            )

            soundfile.write(
                str(wav_out),
                audio,
                16000
            )
    return interval_dict


def pad_inputs(batch):
    names = [item["audio_name"] for item in batch]
    audios = [item["audio"] for item in batch]
    left_windows = [item['left_window'] for item in batch]
    starts = [item['start'] for item in batch]
    input_values = [item["input_values"] for item in batch]
    input_lengths = [item["input_lengths"] for item in batch]
    padded_input_values = pad_sequence(input_values, batch_first=True, padding_value = -1)
    return {
        "input_names" : names,
        "input_audios" : audios,
        "left_windows" : left_windows,
        "starts" : starts,
        "input_lengths" : input_lengths,
        "input_values" : padded_input_values}


def read_csv(data_csv):
    outdata = []
    with open(data_csv, "r") as f:
        data = csv.reader(f)
        for row in data:
            outdata.append(row[0])
    return outdata


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("data_path", type = Path)
    parser.add_argument("model_path", type = Path)
    parser.add_argument("out_path", type = Path)
    parser.add_argument("--num_jobs", type = int, nargs = "?", default = 8, help = "Number of parallel jobs for writing predictions to file (default = 8)")
    parser.add_argument("--device", nargs = "?", type = str, default = "cpu")
    parser.add_argument("--save_tgs", action = "store_true", help = "Write predicted TextGrids and audio files (default: False)")
    parser.add_argument("--save_plots", action = "store_true", help = "Write spectrogram plots with annotation overlays (default: False)")
    parser.add_argument("--clean", action = "store_true", help = "Clean model output directory (default: False)")
    parser.add_argument("--save_logits", action = "store_true", help = "Also write the raw framewise logits to logits.npz (default: False)")
    parser.add_argument("--logits_only", action = "store_true", help = "Only write logits.npz; skip decoding and predictions (default: False)")
    add_decoder_arguments(parser)
    args = parser.parse_args()

    ## check options and build the decoder first, so errors appear before the model loads
    if args.logits_only:
        unused = decoding_options_given(args)
        unused += [flag for flag, given in (("--save_tgs", args.save_tgs), ("--save_plots", args.save_plots)) if given]
        if unused:
            parser.error(f"--logits_only writes no decoded predictions, so these options do nothing: {', '.join(unused)}")
        decoder = None
    else:
        decoder = decoder_from_args(args, parser)
        decoder_name = args.decoder or DEFAULT_DECODER

    if args.device == "cpu":
        import torch
        torch.backends.nnpack.set_flags(False)

    ## set device
    device = torch.device(args.device)

    ## load model
    model = Wav2VOT.from_pretrained(args.model_path).to(device)

    ## get shape of FE for later conversions
    kernel_sizes = model.config.conv_kernel
    strides = model.config.conv_stride

    ## make the output directory if it doesn't already exist
    args.out_path.mkdir(parents = True, exist_ok = True)

    if args.clean:
        print("Cleaning output directory...")
        shutil.rmtree(args.out_path)

    ## load dataset
    data_fpath, data_csv = get_input_data(args.data_path, default = "window_data.csv")

    ## load data into batches (batches not currently supported)
    dataset = Wav2VOTPredictionDataset(data_fpath.joinpath(data_csv))
    prediction_loader = DataLoader(dataset, batch_size = 1, shuffle = False, collate_fn = pad_inputs)

    ## record the run's settings (rewritten with the outputs when it completes)
    record = RunRecord(args.out_path, "vot_predict", args)
    record.update(
        mode = "logits_only" if args.logits_only else "predict",
        decoder = decoder.settings() if decoder is not None else None,
        inputs = {
            "index": data_fpath.joinpath(data_csv),
            "n_tokens": len(dataset),
            "model_path": args.model_path,
            "model_config": {"num_labels": model.config.num_labels,
                             "conv_kernel": list(kernel_sizes), "conv_stride": list(strides)},
        },
    )
    record.write()

    ## run inference on batches
    print(f"Running inference (device = {args.device})")
    predictions = []
    with torch.no_grad():
        for batch in tqdm(prediction_loader, total = len(prediction_loader)):
            inputs = batch['input_values'].to(device)
            logits = model(inputs)["logits"].float().cpu().numpy()

            ## remove padding from tokens using the
            ## input lengths (in FE dimensions)
            unpadded_logits = []
            output_lengths = [get_output_lengths(L, kernel_sizes, strides) for L in batch['input_lengths']]
            for i, L in enumerate(output_lengths):
                unpadded_logits.append(logits[i, :L])

            pred_dict = {
                'logits' : unpadded_logits,
                'names' : batch['input_names'],
                'audios' : batch['input_audios'],
                'lengths' : batch['input_lengths'],
                'left_windows' : batch['left_windows'],
                'starts' : batch['starts']
            }

            predictions.append(pred_dict)

    all_logits = [l for batch in predictions for l in batch.pop('logits')]

    ## optionally save the raw logits (e.g. for decoding later with scripts/vot_decode.py)
    if args.save_logits or args.logits_only:
        args.out_path.mkdir(parents = True, exist_ok = True)
        logits_path = args.out_path.joinpath("logits.npz")
        print(f"Writing logits to {str(logits_path)}")
        save_logits(
            logits_path,
            ids = [name for batch in predictions for name in batch['names']],
            logits = all_logits,
            ## same as librosa.get_duration(y = audio, sr = 16000) in write_predictions
            durations = [len(audio) / 16000 for batch in predictions for audio in batch['audios']],
            left_windows = [w for batch in predictions for w in batch['left_windows']],
            starts = [s for batch in predictions for s in batch['starts']],
            meta = {
                "model_path": str(args.model_path.resolve()),
                "index": str(data_fpath.joinpath(data_csv).resolve()),
                "num_labels": model.config.num_labels,
                "conv_kernel": list(kernel_sizes),
                "conv_stride": list(strides),
                "sample_rate": 16000,
                "device": args.device,
            }
        )
        if args.logits_only:
            record.finish(outputs = {"logits": logits_path})
            print("Done!")
            raise SystemExit(0)

    ## decode framewise logits into frame labels (all tokens at once)
    print(f"Decoding predictions (decoder = {decoder_name})")
    all_labels = decoder.decode_batch(all_logits)
    if getattr(decoder, "n_fallback", 0):
        print(f"Note: {decoder.n_fallback} tokens were too short for --min_dur and were decoded without it")
    position = 0
    for batch in predictions:
        n = len(batch['names'])
        batch['preds'] = all_labels[position:position + n]
        position += n

    print(f"Writing predictions to file (num_jobs = {args.num_jobs})")
    with Pool(args.num_jobs) as pool:
        predicted_intervals = list(tqdm(pool.starmap(
            write_predictions,
            zip(
                predictions,
                repeat(args.save_tgs),
                repeat(args.out_path)
            )), total = len(predictions)))

    predicted_df_path = args.out_path.joinpath("predictions").with_suffix(".csv")
    print(f"Writing predictions to {str(predicted_df_path)}")
    predicted_df = DataFrame.from_records(predicted_intervals)
    predicted_df.to_csv(predicted_df_path, index = False)

    if args.save_plots:
        plots_path = args.out_path.joinpath("plots")
        plots_path.mkdir(parents = True, exist_ok = True)
        print(f"Writing plots to {str(plots_path)}")

        for batch in tqdm(predictions, total = len(predictions)):
            for i in range(len(batch['names'])):

                ## extract information from dicts
                ## (preds are already decoded frame labels)
                name = batch['names'][i]
                preds = batch['preds'][i]
                audio = batch['audios'][i]

                audio_duration = librosa.get_duration(y = audio, sr = 16000)

                plot_path = plots_path.joinpath(name).with_suffix(".pdf")
                plot_spectrogram_with_intervals(
                    audio,
                    preds,
                    plot_path
                )

    ## decoder settings again: includes how many tokens needed the min_dur fallback
    record.finish(
        decoder = decoder.settings(),
        outputs = {
            "predictions": predicted_df_path,
            "logits": args.out_path.joinpath("logits.npz") if args.save_logits else None,
            "textgrids": args.out_path.joinpath("preds") if args.save_tgs else None,
            "plots": args.out_path.joinpath("plots") if args.save_plots else None,
        },
    )
    print("Done!")
