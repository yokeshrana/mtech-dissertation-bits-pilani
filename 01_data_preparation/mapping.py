"""Explicit intent -> specialist-agent mapping for Banking77 and CLINC150.

DESIGN DECISION (document and justify this in the dissertation): the public
intent labels are grouped into the four specialist agents named in the outline.
Several intents are genuinely ambiguous (e.g. ``card_not_working``); review the
mapping with your supervisor and report it in an appendix. Edit the dicts below
to change it; ``tests/test_core.py`` checks that nothing is mapped twice.

CLINC150 is restricted to its ``banking`` and ``credit_cards`` domains (30
intents) because the other eight domains (kitchen, travel, ...) are not
customer-support topics. Out-of-scope (oos) utterances are excluded.
"""
from __future__ import annotations

BANKING77: dict[str, list[str]] = {
    "payments": [
        "automatic_top_up", "balance_not_updated_after_bank_transfer",
        "balance_not_updated_after_cheque_or_cash_deposit", "beneficiary_not_allowed",
        "cancel_transfer", "card_payment_fee_charged", "cash_withdrawal_charge",
        "declined_card_payment", "declined_cash_withdrawal", "declined_transfer",
        "failed_transfer", "pending_card_payment", "pending_cash_withdrawal",
        "pending_top_up", "pending_transfer", "receiving_money",
        "top_up_by_bank_transfer_charge", "top_up_by_card_charge",
        "top_up_by_cash_or_cheque", "top_up_failed", "top_up_limits", "top_up_reverted",
        "topping_up_by_card", "transfer_fee_charged", "transfer_into_account",
        "transfer_not_received_by_recipient", "transfer_timing", "verify_top_up",
    ],
    "disputes": [
        "card_payment_not_recognised", "card_payment_wrong_exchange_rate",
        "cash_withdrawal_not_recognised", "compromised_card",
        "direct_debit_payment_not_recognised", "extra_charge_on_statement",
        "refund_not_showing_up", "request_refund", "reverted_card_payment?",
        "transaction_charged_twice", "wrong_amount_of_cash_received",
        "wrong_exchange_rate_for_cash_withdrawal",
    ],
    "account_access": [
        "activate_my_card", "card_linking", "card_not_working", "card_swallowed",
        "change_pin", "contactless_not_working", "edit_personal_details",
        "lost_or_stolen_card", "lost_or_stolen_phone", "passcode_forgotten", "pin_blocked",
        "terminate_account", "unable_to_verify_identity", "verify_my_identity",
        "verify_source_of_funds", "virtual_card_not_working", "why_verify_identity",
    ],
    "general_help": [
        "age_limit", "apple_pay_or_google_pay", "atm_support", "card_about_to_expire",
        "card_acceptance", "card_arrival", "card_delivery_estimate", "country_support",
        "disposable_card_limits", "exchange_charge", "exchange_rate", "exchange_via_app",
        "fiat_currency_support", "get_disposable_virtual_card", "get_physical_card",
        "getting_spare_card", "getting_virtual_card", "order_physical_card",
        "supported_cards_and_currencies", "visa_or_mastercard",
    ],
}

CLINC150: dict[str, list[str]] = {
    "payments": [
        "transfer", "pay_bill", "bill_balance", "bill_due", "min_payment",
        "order_checks", "card_declined",
    ],
    "disputes": ["report_fraud"],
    "account_access": [
        "account_blocked", "freeze_account", "pin_change", "report_lost_card",
        "damaged_card", "new_card", "application_status",
    ],
    "general_help": [
        "balance", "transactions", "spending_history", "interest_rate", "routing",
        "credit_score", "credit_limit", "rewards_balance", "international_fees", "apr",
        "redeem_rewards", "credit_limit_change", "replacement_card_duration",
        "improve_credit_score", "expiration_date",
    ],
}

MAPS = {"banking77": BANKING77, "clinc150": CLINC150}


def _norm(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def invert(mapping: dict[str, list[str]], agents: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for agent, intents in mapping.items():
        for intent in intents:
            key = _norm(intent)
            if key in out:
                raise ValueError(f"intent {intent!r} mapped twice")
            out[key] = agents.index(agent)
    return out


def intent_to_label(source: str, agents: list[str]) -> dict[str, int]:
    return invert(MAPS[source], agents)
