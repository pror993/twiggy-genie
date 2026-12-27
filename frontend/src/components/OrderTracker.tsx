import { Link } from "react-router";
import { useLiveOrder } from "../api/queries";
import type { OrderStatus } from "../api/types";
import { Loading, Notice } from "./bits";

const STAGES: { status: OrderStatus; label: string }[] = [
  { status: "PLACED", label: "Placed" },
  { status: "ACCEPTED", label: "Accepted" },
  { status: "PREPARING", label: "Cooking" },
  { status: "OUT_FOR_DELIVERY", label: "On the way" },
  { status: "DELIVERED", label: "Delivered" },
];

export const statusLabel = (status: OrderStatus) =>
  STAGES.find((stage) => stage.status === status)?.label ?? "Cancelled";

const clockTime = (iso: string) =>
  new Date(iso).toLocaleTimeString("en-IN", { hour: "numeric", minute: "2-digit" });

export function OrderTracker({ orderId, linked = false }: { orderId: string; linked?: boolean }) {
  const { data: order, error } = useLiveOrder(orderId);
  if (error) return <Notice>{error.message}</Notice>;
  if (!order) return <Loading what="your order" />;

  const reached = STAGES.findIndex((stage) => stage.status === order.status);
  const cancelled = order.status === "CANCELLED";

  return (
    <section className={`tracker${cancelled ? " cancelled" : ""}`} aria-label="Order status">
      <p className="tracker-status" role="status">
        <strong>{statusLabel(order.status)}</strong> from {order.restaurant.name}
        {linked && <Link to={`/orders/${orderId}`}>See order</Link>}
      </p>
      {!cancelled && (
        <>
          <div className="road" aria-hidden="true">
            <svg
              className="scooter"
              viewBox="0 0 74 54"
              style={{ left: `${(reached / (STAGES.length - 1)) * 100}%` }}
            >
              <g stroke="var(--outline)" strokeWidth="3" strokeLinejoin="round" strokeLinecap="round">
                <rect x="4" y="8" width="24" height="20" fill="#ffd21a" />
                <path d="M4 32h30l6 6h10l4-26h7" fill="none" strokeWidth="6" />
                <path d="M4 30h32l6 8H8z" fill="#e4156b" />
                <path d="M48 38l5-24h6l5 24z" fill="#e4156b" />
                <circle cx="17" cy="43" r="8" fill="#a9afcb" />
                <circle cx="59" cy="43" r="8" fill="#a9afcb" />
              </g>
            </svg>
          </div>
          <ol className="stages">
            {STAGES.map(({ status, label }, index) => {
              const event = order.events.find((entry) => entry.status === status);
              return (
                <li key={status} className={index <= reached ? "reached" : ""}>
                  <span>{label}</span>
                  {event && <time dateTime={event.created_at}>{clockTime(event.created_at)}</time>}
                </li>
              );
            })}
          </ol>
        </>
      )}
    </section>
  );
}
