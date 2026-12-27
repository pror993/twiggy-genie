import { useQuery } from "@tanstack/react-query";
import { Link, useParams } from "react-router";
import { orderQuery, useCancelOrder } from "../api/queries";
import { Notice, rupees, VegMark } from "../components/bits";
import { Page } from "../components/Page";
import { OrderTracker } from "../components/OrderTracker";

export function OrderPage() {
  const { id = "" } = useParams();
  const { data: order } = useQuery(orderQuery(id));
  const cancel = useCancelOrder(id);
  const cancellable = order?.status === "PLACED" || order?.status === "ACCEPTED";

  return (
    <main className="stall">
      <Page>
        <p>
          <Link to="/orders">All orders</Link>
        </p>
        <OrderTracker orderId={id} />
        {order && (
          <>
            <ul className="order-items">
              {order.items.map((item) => (
                <li key={item.dish_id ?? item.name}>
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
              <span>{rupees(order.total_inr)}</span>
            </p>
            <p>{order.fulfillment_type === "takeaway" ? "Takeaway" : `Delivering to ${order.delivery_address}`}</p>
            {cancel.error && <Notice>{cancel.error.message}</Notice>}
            {cancellable && (
              <button disabled={cancel.isPending} onClick={() => cancel.mutate()}>
                Cancel order
              </button>
            )}
          </>
        )}
      </Page>
    </main>
  );
}
