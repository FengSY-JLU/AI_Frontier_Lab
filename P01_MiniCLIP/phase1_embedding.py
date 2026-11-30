
import torch
import torch.nn.functional as F


def main():
    # ==========================================
    # 1. Basic configuration
    # ==========================================
    torch.manual_seed(42)

    BATCH_SIZE = 4
    EMBED_DIM = 256

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 65)
    print("P01 Phase 1.1 - Embedding & Similarity Matrix")
    print("=" * 65)

    print(f"Device: {device}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Embedding dimension: {EMBED_DIM}")

    # ==========================================
    # 2. Generate synthetic embeddings
    # ==========================================
    image_features = torch.randn(
        BATCH_SIZE,
        EMBED_DIM,
        device=device
    )

    text_features = torch.randn(
        BATCH_SIZE,
        EMBED_DIM,
        device=device
    )

    print("\n[1] Embedding shapes")
    print("Image:", image_features.shape)
    print("Text :", text_features.shape)

    # ==========================================
    # 3. Calculate L2 norms
    # ==========================================
    image_norms = torch.norm(
        image_features,
        p=2,
        dim=1
    )

    text_norms = torch.norm(
        text_features,
        p=2,
        dim=1
    )

    print("\n[2] Original L2 norms")
    print("Image norms:", image_norms)
    print("Text norms :", text_norms)

    # ==========================================
    # 4. Raw dot-product similarity
    # ==========================================
    raw_similarity = (
        image_features @ text_features.T
    )

    print("\n[3] Raw similarity matrix")
    print(raw_similarity)

    # ==========================================
    # 5. L2 normalization
    # ==========================================
    image_normalized = F.normalize(
        image_features,
        p=2,
        dim=1
    )

    text_normalized = F.normalize(
        text_features,
        p=2,
        dim=1
    )

    print("\n[4] Normalized L2 norms")
    print(torch.norm(image_normalized, dim=1))
    print(torch.norm(text_normalized, dim=1))

    # ==========================================
    # 6. Cosine similarity matrix
    # ==========================================
    similarity_matrix = (
        image_normalized @ text_normalized.T
    )

    print("\n[5] Cosine similarity matrix")
    print(similarity_matrix)

    # ==========================================
    # 7. Positive and negative pairs
    # ==========================================
    labels = torch.arange(
        BATCH_SIZE,
        device=device
    )

    positive_scores = similarity_matrix.diag()

    negative_mask = ~torch.eye(
        BATCH_SIZE,
        dtype=torch.bool,
        device=device
    )

    negative_scores = similarity_matrix[
        negative_mask
    ]

    print("\n[6] Positive pair scores")
    print(positive_scores)

    print("\n[7] Negative pair scores")
    print(negative_scores)

    print(
        "Positive mean:",
        positive_scores.mean().item()
    )

    print(
        "Negative mean:",
        negative_scores.mean().item()
    )

    # ==========================================
    # 8. Retrieval test
    # ==========================================
    predictions = similarity_matrix.argmax(dim=1)

    accuracy = (
        predictions == labels
    ).float().mean()

    print("\n[8] Image-to-Text retrieval")
    print("Predictions:", predictions)
    print("Ground truth:", labels)
    print("Top-1 accuracy:", accuracy.item())

    # ==========================================
    # 9. Verify cosine similarity invariance
    # ==========================================
    scaled_image = image_features * 10.0

    scaled_image_normalized = F.normalize(
        scaled_image,
        p=2,
        dim=1
    )

    scaled_similarity = (
        scaled_image_normalized @ text_normalized.T
    )

    print("\n[9] Scaling invariance test")

    print(
        "Maximum difference:",
        (similarity_matrix - scaled_similarity)
        .abs()
        .max()
        .item()
    )

    # ==========================================
    # 10. Numerical checks
    # ==========================================
    assert similarity_matrix.shape == (
        BATCH_SIZE,
        BATCH_SIZE
    )

    assert torch.allclose(
        torch.norm(image_normalized, dim=1),
        torch.ones(BATCH_SIZE, device=device),
        atol=1e-5
    )

    assert torch.allclose(
        similarity_matrix,
        scaled_similarity,
        atol=1e-5
    )

    print("\nAll numerical checks passed!")
    print("=" * 65)


if __name__ == "__main__":
    main()
