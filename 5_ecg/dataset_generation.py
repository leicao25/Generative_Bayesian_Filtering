"""
MIT-BIH Arrhythmia Dataset → AAMI beat-level sequences (ANSI/AAMI EC57).

Patient-level split: 80% records → train, 20% records → test (no mixing).
Each beat is a 280-sample raw ECG segment centred at the R-peak annotation
(99 samples before + 181 samples after, at 360 Hz) on the MLII channel.

Output
------
data/mitbih_train.pt  and  data/mitbih_test.pt
Each .pt file is a dict with keys:
  beats       FloatTensor  [num_beats, 280]   raw ADC signal (unfiltered)
  labels      LongTensor   [num_beats]        AAMI class index
  records     list[int]    record IDs in this split
  T           DoubleTensor [5, 5]             empirical row-stochastic transition matrix
  class_names list[str]    ['N','S','V','F','Q']

AAMI class index: 0=N  1=S  2=V  3=F  4=Q
"""

from pathlib import Path
import random
import numpy as np
import pandas as pd

# ── AAMI beat-type mapping (ANSI/AAMI EC57) ──────────────────────────────────
AAMI_MAP: dict[str, int] = {
    # N – normal & bundle-branch-block beats
    'N': 0, 'L': 0, 'R': 0, 'e': 0, 'j': 0,
    # S – supraventricular ectopic
    'A': 1, 'a': 1, 'J': 1, 'S': 1,
    # V – ventricular ectopic
    'V': 2, 'E': 2,
    # F – fusion of ventricular and normal
    'F': 3,
    # Q – paced / fusion-of-paced / unclassifiable
    '/': 4, 'f': 4, 'Q': 4,
}
CLASS_NAMES = ['N', 'S', 'V', 'F', 'Q']
NUM_CLASSES  = 5

# ── Dataset constants ─────────────────────────────────────────────────────────
DATA_ROOT    = Path("./data")
DATASET_ROOT = Path("./dataset")
RANDOM_SEED  = 66
FS          = 360           # MIT-BIH sampling rate (Hz)
BEFORE      = 99            # samples before R-peak annotation
AFTER       = 181           # samples after  R-peak annotation
WINDOW_LEN  = BEFORE + AFTER  # 280 samples ≈ 0.78 s
TRAIN_RATIO = 0.8

ALL_RECORDS = sorted([
    100, 101, 102, 103, 104, 105, 106, 107, 108, 109,
    111, 112, 113, 114, 115, 116, 117, 118, 119,
    121, 122, 123, 124,
    200, 201, 202, 203, 205, 207, 208, 209, 210,
    212, 213, 214, 215, 217, 219, 220, 221, 222, 223,
    228, 230, 231, 232, 233, 234,
])


# ── I/O helpers ───────────────────────────────────────────────────────────────

def parse_annotations(record_id: int) -> list[tuple[int, int]]:
    """Read annotation file → list of (sample_index, aami_class) for AAMI beats only."""
    ann_path = DATA_ROOT / f"{record_id}annotations.txt"
    beats = []
    with open(ann_path) as f:
        next(f)  # skip header
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                continue
            beat_type = parts[2]
            if beat_type not in AAMI_MAP:
                continue
            beats.append((int(parts[1]), AAMI_MAP[beat_type]))
    return beats


def extract_record_beats(record_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (beats [N,280], labels [N]) arrays for one record (MLII channel)."""
    signal = pd.read_csv(DATA_ROOT / f"{record_id}.csv").iloc[:, 1].values.astype(np.float32)
    annotations = parse_annotations(record_id)
    beats_list, labels_list = [], []
    for sample_idx, aami_label in annotations:
        start, end = sample_idx - BEFORE, sample_idx + AFTER
        if start < 0 or end > len(signal):
            continue
        beats_list.append(signal[start:end])
        labels_list.append(aami_label)
    return (
        np.array(beats_list,  dtype=np.float32),
        np.array(labels_list, dtype=np.int64),
    )


# ── Greedy balanced patient-level split ──────────────────────────────────────

def _record_tm_counts(labels: np.ndarray) -> np.ndarray:
    T = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.float64)
    for a, b in zip(labels[:-1], labels[1:]):
        T[a, b] += 1
    return T


def _normalize(counts: np.ndarray) -> np.ndarray:
    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return counts / row_sums


def greedy_balanced_split(
    records: list[int],
    record_labels: dict[int, np.ndarray],
    train_ratio: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """
    Greedily assign records to test to minimise ||T_train - T_test||_F.

    Each step, the record whose move to test reduces the Frobenius distance
    between the two normalised transition matrices the most is transferred.
    Running transition-count matrices are updated incrementally (O(K²) per
    candidate) so the whole search is fast regardless of beat count.
    """
    rng = random.Random(seed)

    # Pre-compute per-record raw transition count matrices
    rec_counts: dict[int, np.ndarray] = {
        rec: _record_tm_counts(record_labels[rec]) for rec in records
    }

    n_test = round(len(records) * (1.0 - train_ratio))

    # Initialise: all records in train (shuffle for tie-breaking diversity)
    train = list(records)
    rng.shuffle(train)
    test: list[int] = []

    train_counts = sum(rec_counts[r] for r in train)
    test_counts  = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.float64)

    for step in range(n_test):
        best_rec   = None
        best_score = float("inf")

        for rec in train:
            cand_train = train_counts - rec_counts[rec]
            cand_test  = test_counts  + rec_counts[rec]
            score = float(np.linalg.norm(_normalize(cand_train) - _normalize(cand_test), "fro"))
            if score < best_score:
                best_score = score
                best_rec   = rec

        test.append(best_rec)
        train.remove(best_rec)
        train_counts -= rec_counts[best_rec]
        test_counts  += rec_counts[best_rec]
        print(f"  [split step {step+1}/{n_test}] moved record {best_rec} → test  "
              f"(||ΔT||_F = {best_score:.4f})")

    return sorted(train), sorted(test)


# ── Transition matrix ─────────────────────────────────────────────────────────

def compute_empirical_tm(label_sequences: list[np.ndarray]) -> np.ndarray:
    """Accumulate beat-to-beat transition counts across records, then row-normalise."""
    T = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.float64)
    for labels in label_sequences:
        for a, b in zip(labels[:-1], labels[1:]):
            T[a, b] += 1
    row_sums = T.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return T / row_sums


# ── Pretty-print helpers ──────────────────────────────────────────────────────

def print_distribution(labels: np.ndarray, split: str) -> None:
    total = len(labels)
    print(f"\n=== {split} Set Distribution  (total beats = {total:,}) ===")
    for i, name in enumerate(CLASS_NAMES):
        count = int((labels == i).sum())
        print(f"  {name}: {count:>8,}  ({count / total * 100:.2f}%)")


def print_transition_matrix(T: np.ndarray, split: str) -> None:
    print(f"\n=== {split} Empirical Transition Matrix  (row = from-state, col = to-state) ===")
    print("        " + "".join(f"  {n:^8}" for n in CLASS_NAMES))
    for i, name in enumerate(CLASS_NAMES):
        row = "  ".join(f"{T[i, j]:.5f}" for j in range(NUM_CLASSES))
        print(f"  {name}   [ {row} ]")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # ── Load all records once (avoid double-reading during split) ────────────
    print("Loading all records ...")
    all_beats:  dict[int, np.ndarray] = {}
    all_labels: dict[int, np.ndarray] = {}
    for rec in ALL_RECORDS:
        b, l = extract_record_beats(rec)
        all_beats[rec]  = b
        all_labels[rec] = l
        print(f"  {rec}: {len(l):,} beats")

    # ── Greedy balanced patient-level split ──────────────────────────────────
    print("\nRunning greedy split (minimising ||T_train - T_test||_F) ...")
    train_records, test_records = greedy_balanced_split(
        ALL_RECORDS, all_labels, TRAIN_RATIO, RANDOM_SEED
    )
    print(f"\nTotal records : {len(ALL_RECORDS)}")
    print(f"Train records ({len(train_records)}): {train_records}")
    print(f"Test  records ({len(test_records)}) : {test_records}")

    DATASET_ROOT.mkdir(parents=True, exist_ok=True)

    def save_split_npz(
        records: list[int],
        T: np.ndarray,
        path: Path,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Save per-record beats/labels (temporal order preserved) to a .npz file.

        NPZ layout
        ----------
        records          : int32 [n_records]       sorted record IDs in this split
        class_names      : U2    [5]                ['N','S','V','F','Q']
        T                : float64 [5,5]            empirical transition matrix
        beats_{rec_id}   : float32 [n_beats, 280]  one entry per record
        labels_{rec_id}  : int64  [n_beats]         one entry per record

        Beat order within each record matches the annotation file order (time order).
        """
        save_dict: dict = {
            "records":     np.array(records, dtype=np.int32),
            "class_names": np.array(CLASS_NAMES),
            "T":           T,
        }
        for rec in records:
            save_dict[f"beats_{rec}"]  = all_beats[rec]
            save_dict[f"labels_{rec}"] = all_labels[rec]
        np.savez_compressed(path, **save_dict)
        # also return concatenated arrays for printing
        all_b = np.concatenate([all_beats[r]  for r in records], axis=0)
        all_l = np.concatenate([all_labels[r] for r in records], axis=0)
        return all_b, all_l

    # ── Train split ──────────────────────────────────────────────────────────
    train_label_parts = [all_labels[r] for r in train_records]
    T_train           = compute_empirical_tm(train_label_parts)
    train_beats, train_labels = save_split_npz(
        train_records, T_train, DATASET_ROOT / "mitbih_train.npz"
    )

    # ── Test split ───────────────────────────────────────────────────────────
    test_label_parts = [all_labels[r] for r in test_records]
    T_test           = compute_empirical_tm(test_label_parts)
    test_beats, test_labels = save_split_npz(
        test_records, T_test, DATASET_ROOT / "mitbih_test.npz"
    )

    # ── Summary ──────────────────────────────────────────────────────────────
    print_distribution(train_labels, "Train")
    print_distribution(test_labels,  "Test")
    print_transition_matrix(T_train, "Train")
    print_transition_matrix(T_test,  "Test")

    print("\n" + "=" * 60)
    print(f"Train records ({len(train_records)}): {train_records}")
    print(f"Test  records ({len(test_records)}) : {test_records}")
    print("=" * 60)
    print(f"\nSaved  dataset/mitbih_train.npz  "
          f"({len(train_records)} records, {train_beats.shape[0]:,} beats)")
    print(f"Saved  dataset/mitbih_test.npz   "
          f"({len(test_records)} records, {test_beats.shape[0]:,} beats)")
