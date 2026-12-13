from dataclasses import dataclass
from typing import Dict, Any

@dataclass
class AccessRequestContext:
    user_id: str
    role: str
    mfa_verified: bool
    device_compliant: bool
    geo_anomaly: bool
    resource_sensitivity: str
    behavioural_risk_score: float
    activity_status: str
    threat_category: str
    ml_explanation: str

class ZeroTrustPolicyEngine:
    PILLAR_WEIGHTS = {
        "behavioural_ml": 0.40,
        "identity": 0.20,
        "device": 0.15,
        "network_context": 0.15,
        "resource_sensitivity": 0.10,
    }

    ROLE_PERMISSIONS = {
        "admin": {"low", "medium", "high", "critical"},
        "developer": {"low", "medium", "high"},
        "analyst": {"low", "medium"},
        "contractor": {"low"},
    }

    def evaluate_rbac_baseline(self, ctx: AccessRequestContext) -> Dict[str, Any]:
        allowed = self.ROLE_PERMISSIONS.get(ctx.role.lower(), set())
        permitted = ctx.resource_sensitivity.lower() in allowed
        return {
            "decision": "ALLOW" if permitted else "DENY",
            "reason": (
                f"Static RBAC allows '{ctx.role}' on '{ctx.resource_sensitivity}' resources "
                f"(unaware of live {ctx.threat_category} anomaly)."
                if permitted else
                f"Role '{ctx.role}' lacks static permission for '{ctx.resource_sensitivity}'."
            ),
        }

    def evaluate_zero_trust(self, ctx: AccessRequestContext, step_up_passed: bool = False) -> Dict[str, Any]:
        behav_score = float(ctx.behavioural_risk_score)
        id_score = 10.0 if (ctx.mfa_verified or step_up_passed) else 75.0
        if ctx.role.lower() == "contractor":
            id_score = min(100.0, id_score + 15.0)
        dev_score = 10.0 if ctx.device_compliant else 85.0
        net_score = 85.0 if ctx.geo_anomaly else 10.0
        sens_map = {"low": 15.0, "medium": 35.0, "high": 65.0, "critical": 90.0}
        res_score = sens_map.get(ctx.resource_sensitivity.lower(), 50.0)

        pillar_scores = {
            "Behavioural ML (40%)": round(behav_score, 1),
            "Identity & MFA (20%)": round(id_score, 1),
            "Device Posture (15%)": round(dev_score, 1),
            "Network Context (15%)": round(net_score, 1),
            "Resource Sensitivity (10%)": round(res_score, 1),
        }

        composite_risk = (
            behav_score * self.PILLAR_WEIGHTS["behavioural_ml"]
            + id_score * self.PILLAR_WEIGHTS["identity"]
            + dev_score * self.PILLAR_WEIGHTS["device"]
            + net_score * self.PILLAR_WEIGHTS["network_context"]
            + res_score * self.PILLAR_WEIGHTS["resource_sensitivity"]
        )

        if ctx.threat_category in {"U2R", "DoS"} and behav_score >= 70.0:
            composite_risk = max(composite_risk, 88.0)

        composite_risk = round(min(100.0, composite_risk), 2)
        rbac = self.evaluate_rbac_baseline(ctx)

        if rbac["decision"] == "DENY":
            decision = "DENY (Least Privilege)"
            action = "Blocked: User role is not authorized for this resource tier."
        elif composite_risk >= 70.0:
            decision = "DENY & ISOLATE"
            action = f"Session terminated & source quarantined (Composite Risk {composite_risk}/100 >= 70)."
        elif composite_risk >= 35.0 and not step_up_passed:
            decision = "STEP-UP MFA"
            action = f"Medium risk ({composite_risk}/100): Prompting user for hardware MFA verification."
        else:
            decision = "ALLOW"
            action = f"Access permitted under continuous telemetry monitoring (Risk {composite_risk}/100)."

        return {
            "decision": decision,
            "composite_risk_score": composite_risk,
            "pillar_scores": pillar_scores,
            "action_detail": action,
            "rbac_baseline": rbac,
            "ml_telemetry": {
                "activity_status": ctx.activity_status,
                "threat_category": ctx.threat_category,
                "behavioural_risk_score": behav_score,
                "explanation": ctx.ml_explanation,
            },
        }