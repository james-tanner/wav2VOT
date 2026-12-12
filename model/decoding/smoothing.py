import numpy as np
from .labels import BLANK

def smooth_legacy(pred_labels, min_frame_length = 5, ctc_label = 4):
    ## legacy (Interspeech 2026) version of smoothing decoding

    ## convert to numpy array and make copy
    pred_labels = np.array(pred_labels)
    out = pred_labels.copy()

    ## merge CTC blank labels with previous
    for i in range(len(out)):
        if out[i] == ctc_label:
            if i > 0:
                out[i] = out[i-1]
            ## use preceding non-CTC label if CTC label is first
            else:
                next_non_ctc = np.where(out != ctc_label)[0]
                if len(next_non_ctc) > 0:
                    out[i] = out[next_non_ctc[0]]
                else:
                    raise ValueError(f"Pathological sequence: {out}")

    ## Find predicted boundaries
    change_points = np.where(np.diff(pred_labels) != 0)[0] + 1
    ## concat arrays based on boundaries
    segment_starts = np.r_[0, change_points]
    segment_ends   = np.r_[change_points, len(pred_labels)]

    for start, end in zip(segment_starts, segment_ends):
        seg_len = end - start
        if seg_len < min_frame_length:
            ## replace with previous label if possible, else with next
            if start > 0:
                out[start:end] = out[start - 1]
            else:
                out[start:end] = out[end]

    return out


def smooth_labels(pred_labels, min_frame_length = 5, blank = BLANK):
    pred_labels = np.array(pred_labels)
    out = pred_labels.copy()

    ## merge blank frames with previous label
    for i in range(len(out)):
        if out[i] == blank:
            if i > 0:
                out[i] = out[i - 1]
            ## use first non-blank label if blank is first
            else:
                non_blank = np.where(out != blank)[0]
                if len(non_blank) > 0:
                    out[i] = out[non_blank[0]]
                else:
                    raise ValueError(f"Pathological sequence: {out}")

    change_points = np.where(np.diff(out) != 0)[0] + 1
    segment_starts = np.r_[0, change_points]
    segment_ends = np.r_[change_points, len(out)]

    for start, end in zip(segment_starts, segment_ends):
        if end - start < min_frame_length:
            if start > 0:
                out[start:end] = out[start - 1]
            elif end < len(out):
                out[start:end] = out[end]
    return out


class SmoothingDecoder:
    '''
    Framewise argmax followed by smoothing.
    legacy = True uses smooth_legacy
    '''
    def __init__(self, min_frame_length = 5, legacy = False):
        self.min_frame_length = min_frame_length
        self.legacy = legacy
        self.smooth = smooth_legacy if legacy else smooth_labels

    def settings(self):
        return {"decoder": "smooth_legacy" if self.legacy else "smooth",
                "min_frame_length": self.min_frame_length}

    def decode(self, logits):
        return self.smooth(np.argmax(logits, axis = -1), min_frame_length = self.min_frame_length)

    def decode_batch(self, logits_list):
        return [self.decode(logits) for logits in logits_list]

    def __call__(self, logits):
        return self.decode(logits)
