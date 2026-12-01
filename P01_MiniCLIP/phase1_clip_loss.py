
import torch
import torch.nn.functional as F


# ==========================================
# 1. Manually implement Softmax
# ==========================================
def manual_softmax(logits, dim=1):

    # Numerical stability
    shifted = logits - logits.max(
        dim=dim, keepdim=True
    ).values

    exp_values = torch.exp(shifted)

    probabilities = exp_values / exp_values.sum(
        dim=dim, keepdim=True
    )

    return probabilities


# ==========================================
# 2. Manually implement Log-Softmax
# ==========================================
def manual_log_softmax(logits, dim=1):

    shifted = logits - logits.max(
        dim=dim, keepdim=True
    ).values

    log_denominator = torch.log(
        torch.exp(shifted).sum(
            dim=dim, keepdim=True
        )
    )

    return shifted - log_denominator


# ==========================================
# 3. Manually implement Cross Entropy
# ==========================================
def manual_cross_entropy(logits, labels):

    log_probs = manual_log_softmax(
        logits, dim=1
    )

    batch_size = logits.shape[0]

    row_indices = torch.arange(
        batch_size,
        device=logits.device
    )

    correct_log_probs = log_probs[
        row_indices, labels
    ]

    loss = -correct_log_probs.mean()

    return loss


# ==========================================
# 4. Implement symmetric CLIP Loss
# ==========================================
def clip_loss(logits):

    batch_size = logits.shape[0]

    labels = torch.arange(
        batch_size,
        device=logits.device
    )

    loss_i2t = manual_cross_entropy(
        logits, labels
    )

    loss_t2i = manual_cross_entropy(
        logits.T, labels
    )

    loss = (loss_i2t + loss_t2i) / 2

    return loss, loss_i2t, loss_t2i


# ==========================================
# 5. Main experiment
# ==========================================
def main():

    torch.manual_seed(42)
    torch.set_printoptions(precision=4)

    BATCH_SIZE = 4
    EMBED_DIM = 256
    TEMPERATURE = 0.07

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 65)
    print("P01 Phase 1.2 - CLIP InfoNCE Loss")
    print("=" * 65)

    print("Device:", device)
    print("Temperature:", TEMPERATURE)

    # --------------------------------------
    # Generate differentiable embeddings
    # --------------------------------------
    image_features = torch.randn(
        BATCH_SIZE,
        EMBED_DIM,
        device=device,
        requires_grad=True
    )

    text_features = torch.randn(
        BATCH_SIZE,
        EMBED_DIM,
        device=device,
        requires_grad=True
    )

    # --------------------------------------
    # L2 normalization
    # --------------------------------------
    image_normalized = F.normalize(
        image_features, dim=1
    )

    text_normalized = F.normalize(
        text_features, dim=1
    )

    # --------------------------------------
    # Cosine similarity
    # --------------------------------------
    similarity_matrix = (
        image_normalized
        @ text_normalized.T
    )

    print("\n[1] Similarity matrix")
    print(similarity_matrix.detach())

    # --------------------------------------
    # Temperature scaling
    # --------------------------------------
    logits = similarity_matrix / TEMPERATURE

    # Retain gradient for non-leaf tensor
    logits.retain_grad()

    print("\n[2] Logits")
    print(logits.detach())

    # --------------------------------------
    # Softmax probability distributions
    # --------------------------------------
    probs_i2t = manual_softmax(
        logits, dim=1
    )

    probs_t2i = manual_softmax(
        logits.T, dim=1
    )

    print("\n[3] Image-to-Text probabilities")
    print(probs_i2t.detach())

    print("\n[4] Text-to-Image probabilities")
    print(probs_t2i.detach())

    print("\n[5] Probability row sums")
    print(probs_i2t.sum(dim=1).detach())
    print(probs_t2i.sum(dim=1).detach())

    # --------------------------------------
    # Manual CLIP Loss
    # --------------------------------------
    loss, loss_i2t, loss_t2i = clip_loss(
        logits
    )

    print("\n[6] Manual CLIP Loss")
    print("I2T Loss:", loss_i2t.item())
    print("T2I Loss:", loss_t2i.item())
    print("CLIP Loss:", loss.item())

    # --------------------------------------
    # PyTorch reference implementation
    # --------------------------------------
    labels = torch.arange(
        BATCH_SIZE,
        device=device
    )

    reference_loss = (
        F.cross_entropy(logits, labels)
        + F.cross_entropy(logits.T, labels)
    ) / 2

    difference = (
        loss - reference_loss
    ).abs().item()

    print("\n[7] PyTorch reference")
    print("Reference loss:", reference_loss.item())
    print("Absolute difference:", difference)

    assert torch.allclose(
        loss,
        reference_loss,
        atol=1e-6
    )

    assert torch.allclose(
        probs_i2t,
        F.softmax(logits, dim=1),
        atol=1e-6
    )

    assert torch.allclose(
        probs_t2i,
        F.softmax(logits.T, dim=1),
        atol=1e-6
    )

    # --------------------------------------
    # Backpropagation
    # --------------------------------------
    loss.backward()

    print("\n[8] Logits gradient")
    print(logits.grad)

    print("\n[9] Embedding gradients")
    print("Image gradient shape:",
          image_features.grad.shape)

    print("Text gradient shape:",
          text_features.grad.shape)

    print("Image gradient norm:",
          image_features.grad.norm().item())

    print("Text gradient norm:",
          text_features.grad.norm().item())

    # --------------------------------------
    # Verify theoretical logits gradient
    # --------------------------------------
    with torch.no_grad():

        identity = torch.eye(
            BATCH_SIZE,
            device=device
        )

        theoretical_gradient = (
            probs_i2t
            + probs_t2i.T
            - 2 * identity
        ) / (2 * BATCH_SIZE)

        gradient_error = (
            logits.grad - theoretical_gradient
        ).abs().max().item()

        print("\n[10] Gradient verification")
        print("Maximum gradient error:",
              gradient_error)

        assert torch.allclose(
            logits.grad,
            theoretical_gradient,
            atol=1e-6
        )

    print("\nAll numerical checks passed!")
    print("=" * 65)


if __name__ == "__main__":
    main()
