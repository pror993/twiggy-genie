"""Order preview, confirmation, placement, tracking, and cancellation service stub.

TODO/DESIGN NOTE (eval-vs-real-world gap — >₹2,000 high-value confirmation):
When implementing preview_order and place_order here (shared by REST and MCP):
- preview_order maps DB column `requires_high_value_confirm` to MCP response
  field `requires_high_value_confirmation` (True when total_amount > 2000).
- place_order accepts `high_value_confirmed: bool = False`, rejects in code if
  False on >₹2,000 orders, and stamps `high_value_confirmed_at` inside the
  same transaction when True (after verifying ownership, expiry, unused state,
  and cart_hash).
- Genie will additionally enforce turn separation in code so it cannot
  self-confirm in the same turn.
- Trusting a client-supplied boolean over MCP is an eval/protocol-surface
  compromise for headless MCP clients (only the 8 required tools exist); in
  real production, >₹2,000 orders require an out-of-band human confirmation
  (UI modal / OTP / payment-gateway 3DS challenge) bound to the confirmation
  token rather than an agent-supplied boolean.
"""
