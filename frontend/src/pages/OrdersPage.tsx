import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router";
import { ordersQuery } from "../api/queries";
import { cuisineArt, Loading, Notice, rupees } from "../components/bits";
import { Page } from "../components/Page";
import { statusLabel } from "../components/OrderTracker";

const when = (iso: string) =>
  new Date(iso).toLocaleString("en-IN", { day: "numeric", month: "short", hour: "numeric", minute: "2-digit" });

export function OrdersPage() {
  const { data: orders, error, refetch } = useQuery(ordersQuery);
  return (
    <main className="stall">
      <Page>
        <h1>Your orders</h1>
        {error && <Notice action={<button onClick={() => void refetch()}>Try again</button>}>{error.message}</Notice>}
        {!orders && !error && <Loading what="your orders" />}
        {orders?.length === 0 && (
          <p>
            No orders yet. <Link to="/">Ask Genie for something</Link>
          </p>
        )}
        <ul className="matchboxes">
          {orders?.map((order) => (
            <li key={order.order_id}>
              <img src={cuisineArt(order.restaurant.cuisine)} alt="" loading="lazy" />
              <div>
                <h2>
                  <Link to={`/orders/${order.order_id}`}>{order.restaurant.name}</Link>
                </h2>
                <p>{order.items.map((item) => `${item.quantity} × ${item.name}`).join(", ")}</p>
                <p className="facts">
                  <span>{statusLabel(order.status)}</span>
                  <span>{rupees(order.total_inr)}</span>
                  <span>{when(order.placed_at)}</span>
                </p>
              </div>
            </li>
          ))}
        </ul>
      </Page>
    </main>
  );
}
