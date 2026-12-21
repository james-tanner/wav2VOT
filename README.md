# wav2VOT
<p float="left">
<img width="3600" alt="specs_combined" src="https://github.com/user-attachments/assets/90ce4d67-089f-45df-ae44-e996f92c46df" />
</p>

_wav2VOT_ is a software tool for the automatic estimation of voice onset time (VOT), closure duration, and stop lenition using the wav2vec2 architecture, as reported in Tanner _et al_ (2026).

Paper available [here](https://www.isca-archive.org/interspeech_2026/tanner26_interspeech.html).

## Installation 

Usage of a package manager such as `conda` or `virtualenv` is highly recommended.
[Install Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install)

1. Create conda environment
```
create -n w2vot python=3.14
conda activate w2vot
```

2. Clone the `wav2VOT` repository
```
git clone https://github.com/james-tanner/wav2VOT.git
cd wav2VOT
```

3. Install dependencies
```
pip install -r requirements.txt
```

## Tutorial
A basic usage tutorial can be found in the [examples](https://github.com/james-tanner/wav2VOT/tree/main/examples) directory.

## Usage
_wav2VOT_ has two primary uses: the _prediction_ of {VOT, closure duration, lenition} for a speech corpus, or the _finetraining_ of a wav2VOT model given some annotated data.

### Prediction
#### via CSV (recommended)
To predict stop information for a speech corpus, _wav2VOT_ assumes you have:
1. a directory containing the speech data; and
2. a CSV file containing columns for the filenames, a unique ID for each stop token, and the start/boundaries for the stop tokens in question (i.e. force-aligned boundaries), e.g.
```
stopID,stopFile,stopStart,stopEnd
stop942L,corpusFile001,7.372942,7.380806
stop541L,corpusFile001,7.688801,7.709115
stop444K,corpusFile002,10.996745,11.017715
```

If your data does not exist in this tabular format, and instead exists in e.g., wav-TextGrid pairs, I recommend using the [PolyglotDB](https://polyglotdb.readthedocs.io/) software package to extract the stop labels from your data into a tabular format.

To prepare your data for prediction, run `scripts/prepare_wavs.py`, which will create a metadata CSV and a new directory containing the audio slices for each stop, including the preceding and following context window. For prediction, the following command-line arguments are used:
- path to the stops CSV (`/path/to/your/stops.csv`)
- path to the directory containing the audio files for the corpus (`/path/to/corpus/wavs/`)
- a path for the formatted dataset to be written to (`/path/to/output`)
- `__wav_label`: the column name in the CSV corresponding to the sound file name (e.g., `stopFile`)
- `__obs_label`: the column name in the CSV corrsponding to the unique stop/token ID (e.g., `stopID`)
- `__phone_start`: the column name in the CSV corresponding to the start of the stop in the sound file (e.g. `stopStart`)
- `__phone_end`: the column name in the CSV corresponding to the end of the stop in the sound file (e.g., `stopEnd`)
- `__left_window_[min/max]`: sets the range of left (preceding) context window sizes (in sec, default `0.03`)
- `__right_window_[min/max]`: sets the range of right (following) context window sizes (in sec, default `0.03`)
This script also supports additional customisation for generating the dataset -- run the script with `-h/--help` for more information)

For the corpus data as above, this would called as the following (run from the base `wav2vot` directory:
```
python -m scripts.prepare_wavs /path/to/stops.csv /path/to/corpus/wavs/ /path/to/output --wav_label=stop_file --obs_label=stopID --phone_start=stopStart --phone_end=stopEnd
```

#### via TextGrids (experimental)
If your data instead exists in Praat TextGrid format without any corresponding CSV of stop timestamps, you can use `scripts/prepare_wavs_textgrid.py` to prepare your data for prediction. This script has the following command-line arguments:
- path to the corpus of wav-TextGrid pairs (`/path/to/corpus/`)
- regular-expression of labels to extract (e.g. `^[ptkbdgPTKBDG]$`)
- path for the formatted dataset to be written to (`/path/to/output`)
- `__tiername`: the name of the TextGrid tier to search for labels (default: `phones`)
- the same `window_[min/max]` as above

And would be called e.g.
```
python -m scripts.prepare_wavs_textgrid /path/to/corpus/ "^[ptkbdgPTKBDG]$" /path/to/output --tiername=phones
```

#### Running prediction
Once the corpus has been formatted, you can now run `scripts/vot_predict.py` which will run the prediction. Pretrained _wav2VOT_ models can be downloaded from [the OSF repository](https://doi.org/10.17605/OSF.IO/JQU84). `vot_predict.py` takes the following core command-line arguments:
- path to the data to be predicted (`/path/to/output`)
- path to a pretrained _wav2VOT_ model (`/path/to/model/`)
- path to write predictions (`/path/to/preds`)
- `__device`: whether to use CPU or GPU for running prediction (default = `cpu`)
- `__save_tgs`: whether to create TextGrids for the stop predictions (default = `False`)
- `__save_plots`: whether to create spectrogram images for the stop predictions (default = `False`)

For example:
```
python -m scripts.vot_predict /path/to/output /path/to/model/ /path/to/preds --device="cpu"
```

will generate a `predictions.csv` file containing the {VOT, closure duration, lenition} predictions for each stop (without saving TextGrids or spectrogram plots).

#### Decoding
_wav2VOT_ labels every ~1 ms frame (window, closure, VOT, lenition); a _decoder_ turns these frame labels into the intervals reported in `predictions.csv`. The decoder is chosen with `__decoder`:
- `viterbi` (default): every stop receives exactly one prediction, as window → VOT → window, window → closure → VOT → window, or window → lenition → window. Options:
  - `__min_dur`: minimum segment durations in frames, e.g. `__min_dur closure=5,vot=2` (default: 1)
  - `__bias`: per-class score offsets, e.g. `__bias none=0.5`; positive values favour a class (default: 0)
  - `__blank`: how the CTC blank output is treated, `drop` (default) or `stay`
- `smooth`: the most likely label for each frame, with segments shorter than `__min_frame_length` frames (default: 5) removed. Can produce several, or no, segments for a stop.
- `smooth_legacy`: the decoder used in earlier versions of _wav2VOT_. To reproduce earlier predictions, use `__decoder smooth_legacy` with the same `__min_frame_length` as the original run.

Viterbi decoding replaced the original smoothing after publication. See [Changes to decoding since publication](docs/decoding-changes.md) for the motivation and an evaluation of the differences.

#### Other outputs
- `__save_logits`: also write the model's raw framewise outputs to `logits.npz`, which can be decoded later with any decoder without re-running the model (`scripts/vot_decode.py`)
- `__logits_only`: write only `logits.npz` (no decoding or predictions)

Every run also writes `run_config.json`, recording the command, all settings (including defaults), the model and data paths, the code version and package versions, for reproducibility.

### Training/Finetuning
This section explains how to train or finetune a _wav2VOT_ model with a set of annotated {VOT, closure duration, lenition}. As with prediction, _wav2VOT_ assumes that there exists a directory containing the speech audio files, as well as a CSV metadata. For finetuning, the annotations should exist in the metadata as start/end columns (and binary 0/1 lenition labels if provided, where `0` indicates _non-lenition_ (i.e. the presence of a burst):
```
stopID,stopFile,stopStart,stopEnd,closure_start,lenition
"S07M0833_00611138345L","S07M0833",0.033,0.0687299999999441,0.102740000000024,0
"S07M0833_00615850788L","S07M0833",,0.0360579999999727,0.0551160000000591,1
"S07M0833_00616379657L","S07M0833",0.04,0.0570149999999012,0.0792659999999978,0
"S07M0833_00616777889L","S07M0833",,0.0273429999999826,0.0446849999999677,1
"S07M0833_00617599551L","S07M0833",0.035,0.0454720000000498,0.0775400000000309,0
"S07M0833_00618039568L","S07M0833",0.023,0.0960839999999944,0.122251999999979,0
"S07M0833_00619502161L","S07M0833",0.028,0.0666029999999664,0.10673399999994,0
```

Once processed, the data can be used to finetune a new _wav2VOT_ model using `scripts/vot_train.py`. This script takes the following command-line arguments:
- path to the training data: the processed data directory (`/path/to/output`, which uses its `data.csv`) or a CSV within it
- path to write model checkpoints (`/path/to/checkpoints`)
- `__eval_csv`: path to a CSV to use as the evaluation set (default = `None`). If provided, the training data is used as-is as the training set; otherwise it is split into `train.csv` and `eval.csv` (written to the data directory). Both CSVs need a `wavs/` folder alongside them, and must not share any tokens.
- `__base_model`: path to a pretrained _wav2VOT_ model checkpoint (default = `None`. If not provided, a _wav2VOT_ model with random weights will be initialised). Provide path to a pretrained model if you wish to _finetune_ it to your data.
- `__test_size`: amount of data to be used as test set when splitting (as a fraction, default = `0.2`; not used with `__eval_csv`)
- `__batch_size`: size of batches used in training and testing (default = `64`, reduce for a smaller memory footprint)
- `__num_epochs`: number of training epochs (default = `10`)
- `__eval_steps`: number of steps between testing loop (default = `200`)
- `__save_steps`: number of stops between saving model checkpoints (default = `200`)
- `__use_cpu`: whether to use CPU or GPU for model training (default = `False`)
- `__loss`: the training loss (default = `ce_crf` for a new model; when finetuning, the base model's own loss):
  - `ce_crf`: framewise cross-entropy plus a CRF loss over the same label sequences the Viterbi decoder allows (4 output classes). This trains the model on the same decision the default decoder makes
  - `ce_ctc`: framewise cross-entropy plus a CTC loss, as used for the published models (5 output classes: the 4 labels and a CTC blank). Use `__loss ce_ctc` to reproduce the published training recipe
- `__crf_weight`: weight of the CRF loss relative to the cross-entropy (`ce_crf` only, default = `1.0`)
- `__ignore_lenition_check`: continue without asking when the training data has no usable lenition labels (default = `False`; see below)
- `__best_metric`: the evaluation metric used to choose the checkpoint that is kept (default = `selection_score`). At each evaluation, the eval clips are decoded with the Viterbi decoder (as in prediction) and compared with their annotation:
  - `boundary_mae`: mean absolute boundary error, in frames (~ms), over the boundaries (closure onset, burst, voicing onset, lenition onset and offset) that both the prediction and the annotation have; averaged within each boundary type, then across types; each error capped at 20 frames
  - `sequence_error`: percentage of tokens whose decoded sequence (e.g. window → closure → VOT → window) differs from the annotation
  - `selection_score`: `boundary_mae` + `__sequence_weight` × `sequence_error`, so that boundary accuracy counts most but misclassified tokens still count
  - `framewise_f1`: the share of correctly labelled frames, as used for the published models

  `boundary_mae` alone ignores tokens whose sequence is incorrectly predicted; `sequence_error` alone ignores how boundary accuracy in favour of sequences. All four metrics are logged at every evaluation.
- `__sequence_weight`: weight of `sequence_error` in `selection_score`, in ms of boundary error per percentage point of sequence errors (default = `0.1`)

To reproduce the published training recipe, use `__loss ce_ctc __best_metric framewise_f1`.

Before training, the number of lenited and non-lenited tokens in the training and evaluation sets is printed. A token counts as lenited only if its `lenition` value is `1`; any other value, a blank, or a missing `lenition` column means it is trained as a non-lenited stop. If the training set has no `lenition` column (similarly named columns such as `lenit` are pointed out), values other than 0/1, or only one kind of token, a warning is printed and you are asked whether to continue; in a batch job, training stops instead unless `__ignore_lenition_check` is given.

The loss is recorded in the model's `config.json`. When finetuning a `__base_model` without `__loss`, its own loss is used (the published models are recognised as `ce_ctc`). A model can only be finetuned with the loss matching its number of output classes.

The CRF loss was added after publication. See [Changes to training since publication](docs/training-changes.md) for the motivation and an evaluation against the original loss.

Further training options can be found by using the `--help/-h` flag.

## Citation
Please cite this software as follows:
> Tanner. J., Sonderegger, M., Stuart-Smith, J., Kendall, T., Mielke, J. (2026). 'wav2VOT: automatic estimation of voice onset time, closure duration, and burst realisation with wav2vec2`. Proceedings of Interspeech 2026, 532-537, doi:[10.21437/Interspeech.2026-743](https://www.isca-archive.org/interspeech_2026/tanner26_interspeech.html).
