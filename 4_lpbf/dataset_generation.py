"""Build LPBF NIR window dataset from raw recordings."""

from pathlib import Path
import json
import numpy as np
from scipy.io import loadmat

nir_data_path = Path("/home/lei/20260317_GBF/20260317_bayesian_filter/NIR")
label_path = Path("/home/lei/20260317_GBF/20260323_LPBF/label")
output_path = Path("dataset")

frames_per_ms = 250
window_ms = 0.4
crop_size = 64
test_sample_ids = {"136", "137", "138", "140", "141", "142", "143", "145", "146"}


label_files = sorted([p for p in label_path.iterdir() if p.is_file()])
nir_files = sorted([p for p in nir_data_path.iterdir() if p.is_file()])

label_dict = {p.name[:3]: p for p in label_files}
nir_dict = {p.name[:3]: p for p in nir_files}

common_ids = sorted(set(label_dict.keys()) & set(nir_dict.keys()))
#common_ids = [sample_id for sample_id in common_ids if 66 <= int(sample_id) <= 134]
print("matched ids number:", len(common_ids))


def read_label_file(mat_path):
    # a: bubble generation time
    # b: enter time and leave time
    data = loadmat(mat_path)
    bubble_ms_list = np.array(data["a"]).squeeze().astype(float).reshape(-1)

    b = np.array(data["b"]).squeeze()
    if b.size != 2:
        raise ValueError(f"b should have 2 values, but got {b}")

    enter_ms = float(b.reshape(-1)[0])
    leave_ms = float(b.reshape(-1)[1])
    return bubble_ms_list, enter_ms, leave_ms

def crop_frame(frame, crop_size, threshold_ratio=0.7):
    if frame.ndim != 2:
        raise ValueError(f"frame must be 2D, but got shape {frame.shape}")
    if crop_size <= 0:
        raise ValueError("crop_size must be greater than 0")

    max_value = np.max(frame)
    threshold = max_value * threshold_ratio
    mask = frame >= threshold

    if np.any(mask):
        rows, cols = np.nonzero(mask)
        weights = frame[rows, cols].astype(np.float64)

        center_row = int(round(np.sum(rows * weights) / np.sum(weights)))
        center_col = int(round(np.sum(cols * weights) / np.sum(weights)))
    else:
        max_pos = np.unravel_index(np.argmax(frame), frame.shape)
        center_row, center_col = max_pos

    row_half = crop_size // 2
    row_pad_before = row_half
    row_pad_after = crop_size - row_half - 1

    col_anchor = int(round(crop_size * 2 / 3))
    col_pad_before = col_anchor
    col_pad_after = crop_size - col_anchor - 1

    padded = np.pad(
        frame,
        ((row_pad_before, row_pad_after), (col_pad_before, col_pad_after)),
        mode="constant",
        constant_values=0,
    )

    center_row += row_pad_before
    center_col += col_pad_before

    start_row = center_row - row_half
    start_col = center_col - col_anchor

    cropped = padded[start_row:start_row + crop_size, start_col:start_col + crop_size]

    if cropped.shape != (crop_size, crop_size):
        raise ValueError(f"Unexpected cropped shape: {cropped.shape}")

    return cropped


def preprocess_nir_data(nir_data, crop_size):
    frames = []
    for frame in nir_data:
        frames.append(crop_frame(frame, crop_size))
    return np.stack(frames, axis=0)

def ms_to_frame(time_ms, frames_per_ms=250):
    return int(round(time_ms * frames_per_ms))


def get_valid_frame_range(num_frames, enter_ms, leave_ms, frames_per_ms=250):
    start_frame = max(0, ms_to_frame(enter_ms, frames_per_ms))
    end_frame = min(num_frames, ms_to_frame(leave_ms, frames_per_ms))
    if end_frame <= start_frame:
        return None
    return start_frame, end_frame

def build_samples(nir_data, bubble_ms_list, enter_ms, leave_ms, window_ms, frames_per_ms=250):
    valid_range = get_valid_frame_range(len(nir_data), enter_ms, leave_ms, frames_per_ms)
    if valid_range is None:
        return [], [], []

    start_frame, end_frame = valid_range
    window_frames = ms_to_frame(window_ms, frames_per_ms)
    bubble_frames = np.round(np.array(bubble_ms_list) * frames_per_ms).astype(int)

    samples = []
    labels = []
    infos = []

    current = start_frame
    while current + window_frames <= end_frame:
        next_frame = current + window_frames
        sample = nir_data[current:next_frame]

        has_bubble = np.any((bubble_frames >= current) & (bubble_frames < next_frame))
        label = 1 if has_bubble else 0

        samples.append(sample)
        labels.append(label)
        infos.append({
            "start_frame": current,
            "end_frame": next_frame,
            "label": label,
        })

        current = next_frame

    return samples, labels, infos


all_samples = []
all_labels = []
all_infos = []
train_samples = []
train_labels = []
train_infos = []
test_samples = []
test_labels = []
test_infos = []

for sample_id in common_ids:
    print(f"processing id: {sample_id}")
    nir_file = nir_dict[sample_id]
    label_file = label_dict[sample_id]

    bubble_ms_list, enter_ms, leave_ms = read_label_file(label_file)

    nir_data = np.load(nir_file)
    nir_data = preprocess_nir_data(nir_data, crop_size=crop_size)

    samples, labels, infos = build_samples(
        nir_data,
        bubble_ms_list,
        enter_ms,
        leave_ms,
        window_ms=window_ms,
        frames_per_ms=frames_per_ms,
    )

    all_samples.extend(samples)
    all_labels.extend(labels)

    for info in infos:
        info["sample_id"] = sample_id
        info["data_name"] = nir_file.name
        info["label_name"] = label_file.name
        all_infos.append(info)

    if sample_id in test_sample_ids:
        test_samples.extend(samples)
        test_labels.extend(labels)
        for info in infos:
            test_infos.append(
                {
                    "start_frame": info["start_frame"],
                    "end_frame": info["end_frame"],
                    "label": info["label"],
                    "sample_id": sample_id,
                    "data_name": nir_file.name,
                    "label_name": label_file.name,
                }
            )
    else:
        train_samples.extend(samples)
        train_labels.extend(labels)
        for info in infos:
            train_infos.append(
                {
                    "start_frame": info["start_frame"],
                    "end_frame": info["end_frame"],
                    "label": info["label"],
                    "sample_id": sample_id,
                    "data_name": nir_file.name,
                    "label_name": label_file.name,
                }
            )


X = np.stack(all_samples, axis=0)
y = np.array(all_labels, dtype=np.int64)
X_train = np.stack(train_samples, axis=0)
y_train = np.array(train_labels, dtype=np.int64)
X_test = np.stack(test_samples, axis=0)
y_test = np.array(test_labels, dtype=np.int64)


output_path.mkdir(parents=True, exist_ok=True)

np.save(output_path / "X.npy", X)
np.save(output_path / "y.npy", y)
np.save(output_path / "X_train.npy", X_train)
np.save(output_path / "y_train.npy", y_train)
np.save(output_path / "X_test.npy", X_test)
np.save(output_path / "y_test.npy", y_test)

with open(output_path / "infos.json", "w", encoding="utf-8") as f:
    json.dump(all_infos, f, ensure_ascii=False, indent=2)

with open(output_path / "train_infos.json", "w", encoding="utf-8") as f:
    json.dump(train_infos, f, ensure_ascii=False, indent=2)

with open(output_path / "test_infos.json", "w", encoding="utf-8") as f:
    json.dump(test_infos, f, ensure_ascii=False, indent=2)

print("all samples:", len(X), "train:", len(X_train), "test:", len(X_test))
