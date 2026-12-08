
import math
import torch
import torch.nn.functional as F

torch.manual_seed(42)

# ============================================================
# P01 Phase 1.3 - SigLIP Sigmoid Loss
# ============================================================

print("=" * 65)
print("P01 Phase 1.3 - SigLIP Sigmoid Loss")
print("=" * 65)

device = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 4
EMBED_DIM = 256

print("Device:", device)
print("Batch size:", BATCH_SIZE)
print("Embedding dimension:", EMBED_DIM)

# ------------------------------------------------------------
# 1. Generate image and text features
# ------------------------------------------------------------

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

image_embeddings = F.normalize(image_features, dim=-1)
text_embeddings = F.normalize(text_features, dim=-1)

print("\n[1] Embedding shapes")
print("Image:", image_embeddings.shape)
print("Text :", text_embeddings.shape)

# ------------------------------------------------------------
# 2. Similarity matrix
# ------------------------------------------------------------

similarity = image_embeddings @ text_embeddings.T

print("\n[2] Similarity matrix")
print(similarity.detach())

# ------------------------------------------------------------
# 3. Learnable scale and bias
# ------------------------------------------------------------

# t = exp(logit_scale)
logit_scale = torch.tensor(
    math.log(10.0),
    device=device,
    requires_grad=True
)

# Prior-aware initialization for this small batch.
# For B=4: bias = -log(3)
bias = torch.tensor(
    -math.log(BATCH_SIZE - 1),
    device=device,
    requires_grad=True
)

scale = logit_scale.exp()

print("\n[3] Learnable parameters")
print("Scale:", scale.item())
print("Bias :", bias.item())

# ------------------------------------------------------------
# 4. SigLIP logits
# ------------------------------------------------------------

logits = scale * similarity + bias
logits.retain_grad()

print("\n[4] SigLIP logits")
print(logits.detach())

# ------------------------------------------------------------
# 5. Construct labels
# ------------------------------------------------------------

identity = torch.eye(
    BATCH_SIZE,
    device=device
)

# Positive = +1
# Negative = -1
labels_pm = 2 * identity - 1

# Convert {-1, +1} to {0, 1}
labels_binary = (labels_pm + 1) / 2

print("\n[5] Labels (+1 / -1)")
print(labels_pm)

print("\nBinary labels (1 / 0)")
print(labels_binary)

# ------------------------------------------------------------
# 6. Sigmoid probabilities
# ------------------------------------------------------------

probabilities = torch.sigmoid(logits)

print("\n[6] Sigmoid probabilities")
print(probabilities.detach())

# ------------------------------------------------------------
# 7. Manual SigLIP loss
# ------------------------------------------------------------

loss = -F.logsigmoid(
    labels_pm * logits
).sum() / BATCH_SIZE

print("\n[7] Manual SigLIP Loss")
print("SigLIP Loss:", loss.item())

# ------------------------------------------------------------
# 8. PyTorch BCE reference
# ------------------------------------------------------------

reference_loss = F.binary_cross_entropy_with_logits(
    logits,
    labels_binary,
    reduction="sum"
) / BATCH_SIZE

print("\n[8] PyTorch BCE reference")
print("Reference Loss:", reference_loss.item())

loss_error = abs(
    loss.item() - reference_loss.item()
)

print("Loss error:", loss_error)

assert torch.allclose(
    loss,
    reference_loss,
    atol=1e-6
)

# ------------------------------------------------------------
# 9. Backpropagation
# ------------------------------------------------------------

loss.backward()

# Theoretical gradient:
# dL/dlogits = (sigmoid(logits) - labels) / B

theoretical_gradient = (
    probabilities.detach() - labels_binary
) / BATCH_SIZE

print("\n[9] Theoretical logits gradient")
print(theoretical_gradient)

print("\nAutograd logits gradient")
print(logits.grad)

gradient_error = (
    theoretical_gradient - logits.grad
).abs().max().item()

print("Maximum gradient error:", gradient_error)

assert torch.allclose(
    theoretical_gradient,
    logits.grad,
    atol=1e-6
)

# ------------------------------------------------------------
# 10. Verify bias gradient
# ------------------------------------------------------------

expected_bias_gradient = theoretical_gradient.sum()

print("\n[10] Bias gradient")
print("Manual:", expected_bias_gradient.item())
print("Autograd:", bias.grad.item())

assert torch.allclose(
    expected_bias_gradient,
    bias.grad,
    atol=1e-6
)

# ------------------------------------------------------------
# 11. Verify logit scale gradient
# ------------------------------------------------------------

expected_scale_gradient = (
    theoretical_gradient
    * scale.detach()
    * similarity.detach()
).sum()

print("\n[11] Logit scale gradient")
print("Manual:", expected_scale_gradient.item())
print("Autograd:", logit_scale.grad.item())

assert torch.allclose(
    expected_scale_gradient,
    logit_scale.grad,
    atol=1e-5
)

# ------------------------------------------------------------
# 12. Embedding gradients
# ------------------------------------------------------------

print("\n[12] Embedding gradients")

print(
    "Image gradient norm:",
    image_features.grad.norm().item()
)

print(
    "Text gradient norm:",
    text_features.grad.norm().item()
)

print("\nAll SigLIP numerical checks passed!")
print("=" * 65)
