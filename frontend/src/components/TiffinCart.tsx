import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { useNavigate } from "react-router";
import { cartQuery, useChangeCart } from "../api/queries";
import { useGenie } from "../chat/GenieProvider";
import { Loading, Notice, rupees, VegMark } from "./bits";

/** The live cart, drawn as a steel tiffin carrier with one tier per dish. */
export function TiffinCart() {
  const { data: cart, error, refetch } = useQuery(cartQuery);
  const change = useChangeCart();
  const { busy, send } = useGenie();
  const navigate = useNavigate();
  // On a phone the tiffin floats over the page, so it starts closed.
  const [startsOpen] = useState(() => window.matchMedia("(min-width: 761px)").matches);

  const count = cart?.items.reduce((sum, item) => sum + item.quantity, 0) ?? 0;

  function review() {
    send("Show me the order preview for delivery.");
    void navigate("/");
  }

  return (
    <details className="tiffin" open={startsOpen}>
      <summary>
        <span className="tiffin-handle" aria-hidden="true" />
        <span className="tiffin-lid">
          <span>Your tiffin</span>
          <span>{count === 0 ? "Empty" : `${count} ${count === 1 ? "item" : "items"}, ${rupees(cart!.total_inr)}`}</span>
        </span>
      </summary>

      {error && <Notice action={<button onClick={() => void refetch()}>Try again</button>}>{error.message}</Notice>}
      {!cart && !error && <Loading what="your tiffin" />}

      {cart && (
        <>
          <ul className="tiers">
            {cart.items.map((item) => {
              const setQuantity = (quantity: number) =>
                change.mutate({ dish_id: item.dish_id, quantity, mode: "set" });
              return (
                <li key={item.dish_id} className="tier">
                  <VegMark type={item.veg_type} />
                  <span className="tier-name">{item.name}</span>
                  <span className="tier-price">{rupees(item.line_total_inr)}</span>
                  <span className="stepper">
                    <button
                      disabled={change.isPending || busy}
                      aria-label={item.quantity === 1 ? `Remove ${item.name}` : `One less ${item.name}`}
                      onClick={() => setQuantity(item.quantity - 1)}
                    >
                      −
                    </button>
                    <output>{item.quantity}</output>
                    <button
                      disabled={change.isPending || busy}
                      aria-label={`One more ${item.name}`}
                      onClick={() => setQuantity(item.quantity + 1)}
                    >
                      +
                    </button>
                  </span>
                  {!item.is_safe_for_user && (
                    <span className="tier-warning">Doesn't match your profile. Remove it to order.</span>
                  )}
                </li>
              );
            })}
            {cart.items.length === 0 && (
              <li className="tier tier-empty">Tell Genie what you're craving, or add a dish from a menu.</li>
            )}
          </ul>

          {change.error && <Notice>{change.error.message}</Notice>}

          {cart.restaurant && (
            <div className="tiffin-base">
              <p>
                From <strong>{cart.restaurant.name}</strong>
                {cart.eta_minutes !== null && `, about ${cart.eta_minutes} min away`}
              </p>
              {cart.exceeds_budget && <p className="over">Over your {rupees(cart.user_budget_inr)} budget</p>}
              {cart.note && <p>Add your location in Profile to see delivery time.</p>}
              <p className="total">
                <span>Total</span>
                <span>{rupees(cart.total_inr)}</span>
              </p>
              <button className="primary" disabled={busy || change.isPending} onClick={review}>
                Review order
              </button>
            </div>
          )}
        </>
      )}
    </details>
  );
}
