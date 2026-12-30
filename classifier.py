"""Zero-shot classification: no training, just compare text to label descriptions."""
import numpy as np

# Descriptive labels work much better than single words. Edit these freely.
CATEGORIES: dict[str, str] = {
    "Account": "login, password, profile, email address, account settings",
    "Billing": "payments, charges, refunds, money, invoices",
    "Shipping": "order delivery, tracking, shipping address, courier",
    "Technical": "app crash, bug, slow website, notifications not working",
}


def classify(
    text_vec: np.ndarray, label_vecs: np.ndarray, labels: list[str], threshold: float
) -> tuple[str, float]:
    """Pick the closest label, or 'Unknown' if nothing is close enough."""
    scores = label_vecs @ text_vec
    best = int(np.argmax(scores))
    score = float(scores[best])
    return (labels[best] if score >= threshold else "Unknown"), score
