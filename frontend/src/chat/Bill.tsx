import { useEffect, useState } from "react";
import type { OrderPreview } from "../api/types";
import { rupees, VegMark } from "../components/bits";

function useMinutesLeft(expiresAt: string) {
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 5000);
    return () => clearInterval(timer);
  }, []);
  return Math.ceil((Date.parse(expiresAt) - now) / 60_000);
}

interface Props {
  bill: OrderPreview;
  /** False once a later message has replaced this bill. */
  current: boolean;
  onSend: (message: string) => void;
}

/** Ordering goes through chat, so Genie's own confirmation checks stay in force. */
export function Bill({ bill, current, onSend }: Props) {
  const minutesLeft = useMinutesLeft(bill.expires_at);

  return (
    <section className="bill" aria-label="Order preview">
      <h3>{bill.restaurant.name}</h3>
      <ul>
        {bill.items.map((item) => (
          <li key={item.dish_id}>
            <VegMark type={item.veg_type} />
            <span>
              {item.quantity} × {item.name}
            </span>
            <span>{rupees(item.line_total_inr)}</span>
          </li>
        ))}
      </ul>
      <p className="total">
        <span>Total</span>
        <span>{rupees(bill.total_inr)}</span>
      </p>
      <p>
        {bill.fulfillment_type === "takeaway"
          ? `Pick up in about ${bill.prep_time_minutes} min`
          : `To ${bill.delivery_address}${bill.eta_minutes === null ? "" : `, about ${bill.eta_minutes} min`}`}
      </p>
      {bill.exceeds_user_budget && <p className="over">Over your {rupees(bill.user_budget_inr)} budget</p>}
      {bill.requires_high_value_confirmation && (
        <p className="over">This is above ₹2,000, so Genie may ask you to confirm twice.</p>
      )}

      {current && minutesLeft > 0 && (
        <div className="bill-actions">
          <button className="primary" onClick={() => onSend("Yes, place the order.")}>
            Place order
          </button>
          <span>Valid for {minutesLeft} min</span>
        </div>
      )}
      {current && minutesLeft <= 0 && (
        <div className="bill-actions">
          <button onClick={() => onSend("Show me the order preview again.")}>Get a fresh bill</button>
          <span>This one expired</span>
        </div>
      )}
      {!current && <p className="bill-old">Replaced by a later message</p>}
    </section>
  );
}
