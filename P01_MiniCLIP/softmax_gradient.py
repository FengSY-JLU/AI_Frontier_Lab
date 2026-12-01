
import torch
import torch.nn.functional as F

torch.set_printoptions(precision=6)

# 1. Initialize logits
z = torch.tensor(
    [0.5, -0.2, 1.5, -0.3],
    dtype=torch.float64,
    requires_grad=True
)

# 2. Ground truth distribution
y = torch.tensor(
    [1.0, 0.0, 0.0, 0.0],
    dtype=torch.float64
)

# 3. Softmax
p = torch.softmax(z, dim=0)

print("Logits:")
print(z.detach())

print("\nSoftmax probabilities:")
print(p.detach())

# 4. Manually calculate Softmax Jacobian
J_manual = torch.diag(p) - torch.outer(p, p)

print("\nManual Softmax Jacobian:")
print(J_manual.detach())

# 5. PyTorch automatic Jacobian
J_autograd = torch.autograd.functional.jacobian(
    lambda x: torch.softmax(x, dim=0),
    z
)

print("\nAutograd Softmax Jacobian:")
print(J_autograd)

# 6. Verify Jacobian
assert torch.allclose(
    J_manual,
    J_autograd,
    atol=1e-10
)

# 7. Cross Entropy
loss = -(y * F.log_softmax(z, dim=0)).sum()

print("\nCross Entropy Loss:")
print(loss.item())

# 8. Backpropagation
loss.backward()

# 9. Theoretical gradient
gradient_manual = p.detach() - y

print("\nManual gradient (p - y):")
print(gradient_manual)

print("\nAutograd gradient:")
print(z.grad)

# 10. Verify gradient
assert torch.allclose(
    gradient_manual,
    z.grad,
    atol=1e-10
)

print("\nMaximum gradient error:")
print(
    (gradient_manual - z.grad)
    .abs().max().item()
)

print("\nAll mathematical checks passed!")
