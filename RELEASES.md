# Releases

## 1.0.0

- Sim Hours run: `01a27dae-bef0-71fd-aae1-4350c6e5d3c3`, order `check-order-1` (new_product)
- Built by: vdh-stage-loop (builder gemini:gemini-3.5-flash-lite, examiner groq:openai/gpt-oss-120b)
- Stages passed the gate: generate_idempotency_key, calculate_refund_amount
- Left out by the gate (the app uses the model for these): determine_ticket_status_after_reply, validate_ticket_payload
- Built at: 2026-12-16T07:14:58Z
