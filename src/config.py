"""Business actions, assumed costs and policy thresholds."""
from __future__ import annotations
from dataclasses import dataclass, field

@dataclass(frozen=True)
class Config:
    # Actions available to the policy
    actions: tuple = ("no_action", "app_notification", "sms_reminder", "phone_call", "payment_arrangement")

    # Assumed action costs in euros
    action_cost: dict[str, float] = field(default_factory=lambda: {
        "no_action": 0.0,
        "app_notification": 0.02,
        "sms_reminder": 0.10,
        "phone_call": 6.0,
        "payment_arrangement": 20.0,
    })

    # Assumed value of a customer returning to a regular payment schedule within 30 days
    repayment_value: float = 250.0

    # Actions that involve direct contact with the customer
    personal_actions: tuple = ("phone_call", "payment_arrangement")

    # Customers above this arrears 'days past due' threshold are not eligible for digital-only actions
    max_dpd_digital_only: int = 45


CONFIG = Config()
ACTIONS = list(CONFIG.actions)