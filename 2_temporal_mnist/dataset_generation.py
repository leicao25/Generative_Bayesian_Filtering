from torchvision import datasets, transforms
from pathlib import Path
import torch

# summary of the dataset
transform = transforms.ToTensor()

train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset  = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

print("=== Training Set ===")
for digit in range(4):
    count = sum(1 for label in train_dataset.targets if label == digit)
    print(f"  Digit {digit}: {count}")

print("\n=== Test Set ===")
for digit in range(4):
    count = sum(1 for label in test_dataset.targets if label == digit)
    print(f"  Digit {digit}: {count}")



####dataset generation
DIGITS = [0, 1, 2, 3]
NUM_STATES = 4
SEQUENCE_LENGTH = 500
NUM_TRAIN_SEQ = 50
NUM_TEST_SEQ = 8
DATA_ROOT = Path("./data")
RANDOM_SEED = 42

# Doubly stochastic matrix (row sums = col sums = 1) with fixed diagonal.
# Uniform stationary distribution π = [1/4, 1/4, 1/4, 1/4] is guaranteed
# because col sums = 1 forces balanced inflow/outflow per state.
# Off-diagonal values are the minimum-variance symmetric solution to the
# transportation constraints imposed by the fixed escape rates [0.08, 0.05, 0.10, 0.09].
A = torch.tensor(
        [
            [ 23/25,   1/60,    2/75,  11/300],
            [  1/60,  19/20,  7/600,  13/600],
            [  2/75,  7/600, 93/100,  19/600],
            [11/300, 13/600, 19/600,  91/100],
        ],
        dtype=torch.float32,
    )


def sample_state_sequence(
    transition_matrix: torch.Tensor,
    length: int,
    generator: torch.Generator,
    initial_state: int,
) -> torch.Tensor:
    states = torch.empty(length, dtype=torch.long)
    states[0] = initial_state
    for idx in range(1, length):
        current_state = states[idx - 1].item()
        next_probs = transition_matrix[current_state]
        states[idx] = torch.multinomial(next_probs, 1, generator=generator).item()
    return states


def load_digit_pools(digits: list, train: bool) -> dict:
    dataset = datasets.MNIST(root=str(DATA_ROOT), train=train, download=True)
    pools = {}
    for digit in digits:
        mask = dataset.targets == digit
        pools[digit] = (dataset.data[mask].float() / 255.0 > 0.5).float()
    return pools


def make_shuffled_queues(digit_pools: dict, generator: torch.Generator) -> dict:
    queues = {}
    for digit, pool in digit_pools.items():
        perm = torch.randperm(pool.size(0), generator=generator).tolist()
        queues[digit] = perm
    return queues


def pop_index(queues: dict, digit: int, pool_size: int, generator: torch.Generator) -> int:
    if len(queues[digit]) == 0:
        perm = torch.randperm(pool_size, generator=generator).tolist()
        queues[digit] = perm
    return queues[digit].pop()


def generate_sequences(
    num_sequences: int,
    digit_pools: dict,
    generator: torch.Generator,
) -> tuple:
    all_images = []
    all_labels = []
    all_states = []

    queues = make_shuffled_queues(digit_pools, generator)

    for _ in range(num_sequences):
        initial_state = torch.randint(0, NUM_STATES, (1,), generator=generator).item()
        states = sample_state_sequence(A, SEQUENCE_LENGTH, generator, initial_state)

        images = []
        labels = torch.empty(SEQUENCE_LENGTH, dtype=torch.long)
        for idx, state in enumerate(states.tolist()):
            pool = digit_pools[state]
            sample_idx = pop_index(queues, state, pool.size(0), generator)
            images.append(pool[sample_idx])
            labels[idx] = state

        all_images.append(torch.stack(images, dim=0))
        all_labels.append(labels)
        all_states.append(states)

    return torch.stack(all_images), torch.stack(all_labels), torch.stack(all_states)


def print_label_distribution(labels: torch.Tensor, split: str) -> None:
    flat = labels.view(-1)
    total = flat.numel()
    print(f"=== {split} Set (total={total}) ===")
    for state in sorted(flat.unique().tolist()):
        count = (flat == state).sum().item()
        print(f"  State {int(state)}: {count:>6}  ({count / total * 100:.1f}%)")


if __name__ == "__main__":
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(RANDOM_SEED)

    train_pools = load_digit_pools(DIGITS, train=True)
    train_images, train_labels, train_states = generate_sequences(NUM_TRAIN_SEQ, train_pools, generator)
    torch.save(
        {"images": train_images, "labels": train_labels, "states": train_states, "A": A},
        DATA_ROOT / "temporal_mnist_train.pt",
    )
    print(f"Train saved: images={train_images.shape}, labels={train_labels.shape}")
    print_label_distribution(train_labels, "Train")

    test_pools = load_digit_pools(DIGITS, train=False)
    test_images, test_labels, test_states = generate_sequences(NUM_TEST_SEQ, test_pools, generator)
    torch.save(
        {"images": test_images, "labels": test_labels, "states": test_states, "A": A},
        DATA_ROOT / "temporal_mnist_test.pt",
    )
    print(f"Test saved:  images={test_images.shape}, labels={test_labels.shape}")
    print_label_distribution(test_labels, "Test")