
import math
import csv
from pathlib import Path

import torch
import torch.nn.functional as F


# ============================================================
# 1. Configuration
# ============================================================

torch.manual_seed(42)
torch.set_printoptions(precision=4)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 4
EMBED_DIM = 256
SCALE = 10.0
BIAS = -math.log(BATCH_SIZE - 1)

LEARNING_RATE = 2.0
STEPS = 200

REPORT_STEPS = [0, 1, 5, 10, 25, 50, 100, 200]


# ============================================================
# 2. Similarity and loss functions
# ============================================================

def compute_similarity(image, text):

    image = F.normalize(image, dim=-1)
    text = F.normalize(text, dim=-1)

    return image @ text.T


def clip_loss(logits):

    labels = torch.arange(
        logits.shape[0],
        device=logits.device
    )

    loss_i2t = F.cross_entropy(logits, labels)
    loss_t2i = F.cross_entropy(logits.T, labels)

    return (loss_i2t + loss_t2i) / 2


def siglip_loss(logits):

    batch_size = logits.shape[0]

    identity = torch.eye(
        batch_size,
        device=logits.device
    )

    labels = 2 * identity - 1

    loss = -F.logsigmoid(
        labels * logits
    ).sum() / batch_size

    return loss


def compute_loss(base_logits, method):

    if method == "CLIP":
        return clip_loss(base_logits)

    elif method == "SigLIP":
        return siglip_loss(base_logits + BIAS)

    else:
        raise ValueError(method)


# ============================================================
# 3. Experiment A: Gradient coupling
# ============================================================

def compute_gradient(base_logits, method):

    logits = base_logits.detach().clone()
    logits.requires_grad_(True)

    loss = compute_loss(logits, method)

    gradient = torch.autograd.grad(
        loss, logits
    )[0]

    return gradient.detach()


def gradient_experiment(initial_similarity):

    print("\n" + "=" * 65)
    print("Experiment A: Gradient Coupling")
    print("=" * 65)

    base_logits = SCALE * initial_similarity

    # Only change one positive-pair logit.
    perturbed_logits = base_logits.clone()
    perturbed_logits[0, 0] += 1.0

    for method in ["CLIP", "SigLIP"]:

        grad_before = compute_gradient(
            base_logits, method
        )

        grad_after = compute_gradient(
            perturbed_logits, method
        )

        difference = grad_after - grad_before

        print(f"\n[{method}]")

        print("Initial gradient:")
        print(grad_before)

        print("\nGradient change after Z[0,0] += 1:")
        print(difference)

        print(
            "Initial gradient sum:",
            grad_before.sum().item()
        )

        print(
            "Gradient change at Z[0,1]:",
            difference[0, 1].item()
        )

        print(
            "Gradient change at Z[1,0]:",
            difference[1, 0].item()
        )

        mask = torch.ones_like(
            difference,
            dtype=torch.bool
        )

        mask[0, 0] = False

        other_change = difference[mask].abs().max()

        print(
            "Maximum change at other logits:",
            other_change.item()
        )

        if method == "SigLIP":

            assert other_change.item() < 1e-6

        else:

            assert other_change.item() > 1e-6

            assert abs(
                grad_before.sum().item()
            ) < 1e-6

    print("\nGradient coupling checks passed!")


# ============================================================
# 4. Evaluation metrics
# ============================================================

@torch.no_grad()
def evaluate(image, text, method):

    similarity = compute_similarity(image, text)

    loss = compute_loss(
        SCALE * similarity, method
    )

    labels = torch.arange(
        BATCH_SIZE, device=DEVICE
    )

    negative_mask = ~torch.eye(
        BATCH_SIZE,
        dtype=torch.bool,
        device=DEVICE
    )

    positive_mean = similarity.diag().mean()

    negative_mean = similarity[
        negative_mask
    ].mean()

    accuracy_i2t = (
        similarity.argmax(dim=1) == labels
    ).float().mean()

    accuracy_t2i = (
        similarity.argmax(dim=0) == labels
    ).float().mean()

    return {
        "loss": loss.item(),
        "positive_mean": positive_mean.item(),
        "negative_mean": negative_mean.item(),
        "similarity_gap": (
            positive_mean - negative_mean
        ).item(),
        "accuracy_i2t": accuracy_i2t.item(),
        "accuracy_t2i": accuracy_t2i.item()
    }


# ============================================================
# 5. Experiment B: Train embeddings
# ============================================================

def train_embeddings(method, image_init, text_init):

    # Each method starts from identical embeddings.
    image = torch.nn.Parameter(
        image_init.detach().clone()
    )

    text = torch.nn.Parameter(
        text_init.detach().clone()
    )

    optimizer = torch.optim.SGD(
        [image, text],
        lr=LEARNING_RATE
    )

    history = []

    print("\n" + "=" * 65)
    print(f"Experiment B: Training {method}")
    print("=" * 65)

    for step in range(STEPS + 1):

        # Evaluate before the next parameter update.
        metrics = evaluate(image, text, method)

        history.append({
            "method": method,
            "step": step,
            **metrics
        })

        if step in REPORT_STEPS:

            print(
                f"Step {step:3d} | "
                f"Loss: {metrics['loss']:.6f} | "
                f"Pos: {metrics['positive_mean']:.4f} | "
                f"Neg: {metrics['negative_mean']:.4f} | "
                f"Gap: {metrics['similarity_gap']:.4f} | "
                f"I2T: {metrics['accuracy_i2t']:.2f} | "
                f"T2I: {metrics['accuracy_t2i']:.2f}"
            )

        if step == STEPS:
            break

        # 1. Clear previous gradients.
        optimizer.zero_grad()

        # 2. Forward pass.
        similarity = compute_similarity(image, text)

        base_logits = SCALE * similarity

        loss = compute_loss(base_logits, method)

        # 3. Backward pass.
        loss.backward()

        # 4. Update trainable parameters.
        optimizer.step()

    print("\nFinal similarity matrix:")

    with torch.no_grad():
        print(compute_similarity(image, text))

    return history


# ============================================================
# 6. Save experimental results
# ============================================================

def save_results(history):

    output_dir = (
        Path(__file__).resolve().parent / "outputs"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / "phase1_comparison.csv"
    )

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(history[0].keys())
        )

        writer.writeheader()
        writer.writerows(history)

    print("\nResults saved to:")
    print(output_path)


# ============================================================
# 7. Main
# ============================================================

def main():

    print("Device:", DEVICE)
    print("Batch size:", BATCH_SIZE)
    print("Embedding dimension:", EMBED_DIM)
    print("Scale:", SCALE)
    print("SigLIP bias:", BIAS)
    print("Learning rate:", LEARNING_RATE)
    print("Training steps:", STEPS)

    image_init = torch.randn(
        BATCH_SIZE,
        EMBED_DIM,
        device=DEVICE
    )

    text_init = torch.randn(
        BATCH_SIZE,
        EMBED_DIM,
        device=DEVICE
    )

    initial_similarity = compute_similarity(
        image_init, text_init
    )

    print("\nInitial similarity matrix:")
    print(initial_similarity)

    gradient_experiment(initial_similarity)

    clip_history = train_embeddings(
        "CLIP", image_init, text_init
    )

    siglip_history = train_embeddings(
        "SigLIP", image_init, text_init
    )

    save_results(
        clip_history + siglip_history
    )

    print("\nAll experiments completed!")


if __name__ == "__main__":
    main()
