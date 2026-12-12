from .labels import NONE, CLOSURE, VOT, LENITION, BLANK, NUM_CLASSES, CLASS_NAMES
from .smoothing import SmoothingDecoder, smooth_labels, smooth_legacy
from .viterbi import ViterbiDecoder

DECODER_NAMES = ["viterbi", "smooth", "smooth_legacy"]
DEFAULT_DECODER = "viterbi"
DEFAULT_MIN_FRAME_LENGTH = 5


def parse_options(text, cast):
    if not text:
        return {}
    options = {}
    for item in text.split(","):
        key, _, value = item.partition("=")
        if not value:
            raise ValueError(f"Expected key=value, got {item!r}")
        options[key.strip()] = cast(value)
    return options


def build_decoder(name = DEFAULT_DECODER, min_frame_length = None, min_dur = None, bias = None, blank = None):
    '''
    Build a decoder from command-line style options, refusing options
    that the chosen decoder would ignore.
    '''
    if name not in DECODER_NAMES:
        raise ValueError(f"Unknown decoder {name!r}; choose from {DECODER_NAMES}")

    if name == "viterbi":
        if min_frame_length is not None:
            raise ValueError("--min_frame_length applies to the smoothing decoders; "
                             "for viterbi use --min_dur (e.g. --min_dur vot=2,closure=5)")
        min_dur = parse_options(min_dur, int) if isinstance(min_dur, str) or min_dur is None else dict(min_dur)
        bias = parse_options(bias, float) if isinstance(bias, str) or bias is None else dict(bias)
        return ViterbiDecoder(min_dur = min_dur, bias = bias, blank = blank or "drop")

    given = [flag for flag, value in (("--min_dur", min_dur), ("--bias", bias), ("--blank", blank)) if value]
    if given:
        raise ValueError(f"{', '.join(given)} only apply to the viterbi decoder; "
                         f"for {name} use --min_frame_length")
    if min_frame_length is None:
        min_frame_length = DEFAULT_MIN_FRAME_LENGTH
    return SmoothingDecoder(min_frame_length = min_frame_length, legacy = (name == "smooth_legacy"))


def add_decoder_arguments(parser):
    group = parser.add_argument_group("decoding")
    ## default None (resolved in decoder_from_args) so that scripts can tell
    ## whether any decoding option was given explicitly
    group.add_argument("--decoder", choices = DECODER_NAMES, default = None,
                       help = f"How framewise predictions become intervals (default: {DEFAULT_DECODER})")
    group.add_argument("--min_frame_length", type = int, default = None,
                       help = f"smooth/smooth_legacy only: minimum segment length in frames, ~ms (default: {DEFAULT_MIN_FRAME_LENGTH})")
    group.add_argument("--min_dur", type = str, default = None,
                       help = "viterbi only: minimum segment durations in frames, e.g. closure=5,vot=2,lenition=5,none=3 (default: 1)")
    group.add_argument("--bias", type = str, default = None,
                       help = "viterbi only: per-class log-score biases, e.g. none=0.5,lenition=-0.2 (default: 0)")
    group.add_argument("--blank", choices = ["drop", "stay"], default = None,
                       help = "viterbi only: CTC blank handling (default: drop)")
    return parser


def decoding_options_given(args):
    options = (("--decoder", args.decoder), ("--min_frame_length", args.min_frame_length),
               ("--min_dur", args.min_dur), ("--bias", args.bias), ("--blank", args.blank))
    return [flag for flag, value in options if value is not None]


def decoder_from_args(args, parser = None):
    try:
        return build_decoder(args.decoder or DEFAULT_DECODER, args.min_frame_length, args.min_dur, args.bias, args.blank)
    except ValueError as e:
        if parser is not None:
            parser.error(str(e))
        raise
