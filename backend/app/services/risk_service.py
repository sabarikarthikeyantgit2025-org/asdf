class RiskScoringService:
    """
    Application-level risk scoring.

    IMPORTANT:
    These thresholds are configurable application defaults.
    They are NOT claimed to be scientifically validated
    universal zero-day thresholds.
    """

    def __init__(
        self,
        anomaly_low_threshold: float = 1.0,
        anomaly_high_threshold: float = 5.0,
        malicious_confidence_threshold: float = 0.50,
    ):
        self.anomaly_low_threshold = anomaly_low_threshold
        self.anomaly_high_threshold = anomaly_high_threshold
        self.malicious_confidence_threshold = (
            malicious_confidence_threshold
        )

    def calculate_risk(
        self,
        predicted_class: str,
        confidence: float,
        anomaly_score: float,
    ):
        is_benign = predicted_class == "BENIGN"

        # ---------------------------------------------------------
        # Signal 1: classification
        # ---------------------------------------------------------
        classification_malicious = (
            not is_benign
            and confidence >= self.malicious_confidence_threshold
        )

        # ---------------------------------------------------------
        # Signal 2: reconstruction anomaly
        # ---------------------------------------------------------
        if anomaly_score >= self.anomaly_high_threshold:
            anomaly_level = "high"
        elif anomaly_score >= self.anomaly_low_threshold:
            anomaly_level = "medium"
        else:
            anomaly_level = "low"

        # ---------------------------------------------------------
        # Combine signals
        # ---------------------------------------------------------
        if classification_malicious and anomaly_level == "high":
            risk_level = "critical"
        elif classification_malicious:
            risk_level = "high"
        elif anomaly_level == "high":
            risk_level = "high"
        elif anomaly_level == "medium":
            risk_level = "medium"
        else:
            risk_level = "low"

        # ---------------------------------------------------------
        # Human-readable reason
        # ---------------------------------------------------------
        if classification_malicious and anomaly_level == "high":
            reason = (
                "Malicious classification with high reconstruction "
                "anomaly."
            )
        elif classification_malicious:
            reason = (
                "Traffic classified as malicious with sufficient "
                "confidence."
            )
        elif anomaly_level == "high":
            reason = (
                "Traffic has a high reconstruction anomaly score "
                "despite no high-confidence malicious classification."
            )
        elif anomaly_level == "medium":
            reason = (
                "Traffic shows moderate reconstruction anomaly."
            )
        else:
            reason = "No high-risk signal detected."

        return {
            "risk_level": risk_level,
            "anomaly_level": anomaly_level,
            "classification_malicious": classification_malicious,
            "reason": reason,
        }
