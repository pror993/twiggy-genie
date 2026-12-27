import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useParams } from "react-router";
import { ApiError } from "../api/client";
import { menuQuery, useChangeCart } from "../api/queries";
import type { Dish } from "../api/types";
import { allergenName, cuisineArt, Loading, Notice, RestaurantFacts, rupees, Spice, VegMark } from "../components/bits";
import { Page } from "../components/Page";
import { TiffinCart } from "../components/TiffinCart";

/** Reasons arrive as "CODE: explanation". */
const explain = (reason: string) => {
  const text = reason.slice(reason.indexOf(": ") + 2);
  return reason.startsWith("ALLERGEN") ? `You're allergic: ${allergenName(text)}` : "Doesn't fit your diet";
};

function DishRow({ dish, open }: { dish: Dish; open: boolean }) {
  const add = useChangeCart();
  const conflict = add.error instanceof ApiError && add.error.code === "CART_RESTAURANT_CONFLICT";
  const addDish = (replace_cart = false) =>
    add.mutate({ dish_id: dish.dish_id, quantity: 1, mode: "add", replace_cart });

  return (
    <li className={dish.is_safe_for_user ? "dish" : "dish unsafe"}>
      <VegMark type={dish.veg_type} />
      <div>
        <h3>{dish.name}</h3>
        <p className="facts">
          <Spice level={dish.spice_level} />
          <span>★ {dish.rating.toFixed(1)}</span>
          {dish.allergens.length > 0 && <span>Contains {dish.allergens.map(allergenName).join(", ")}</span>}
        </p>
        {dish.unsafe_reasons.map((reason) => (
          <p key={reason} className="over">
            {explain(reason)}
          </p>
        ))}
        {add.error && !conflict && <Notice>{add.error.message}</Notice>}
        {conflict && (
          <Notice action={<button onClick={() => addDish(true)}>Empty it and add this</button>}>
            Your tiffin has food from another restaurant.
          </Notice>
        )}
      </div>
      <span className="dish-price">{rupees(dish.price_inr)}</span>
      {dish.is_safe_for_user && (
        <button disabled={!open || add.isPending} aria-label={`Add ${dish.name}`} onClick={() => addDish()}>
          Add
        </button>
      )}
    </li>
  );
}

export function MenuPage() {
  const { id = "" } = useParams();
  const { data: menu, error, refetch } = useQuery(menuQuery(id));
  const [showUnsafe, setShowUnsafe] = useState(false);
  const unsafeCount = menu?.dishes.filter((dish) => !dish.is_safe_for_user).length ?? 0;

  return (
    <main className="stall">
      <Page>
        <p>
          <Link to="/restaurants">All restaurants</Link>
        </p>
        {error && <Notice action={<button onClick={() => void refetch()}>Try again</button>}>{error.message}</Notice>}
        {!menu && !error && <Loading what="the menu" />}
        {menu && (
          <>
            <div className="menu-head">
              <img src={cuisineArt(menu.restaurant.cuisine)} alt="" />
              <div>
                <h1>{menu.restaurant.name}</h1>
                <RestaurantFacts restaurant={menu.restaurant} />
              </div>
            </div>
            {unsafeCount > 0 && (
              <label className="check">
                <input type="checkbox" checked={showUnsafe} onChange={(e) => setShowUnsafe(e.target.checked)} />
                Show {unsafeCount} {unsafeCount === 1 ? "dish" : "dishes"} that {unsafeCount === 1 ? "isn't" : "aren't"} safe for you
              </label>
            )}
            <ul className="dishes">
              {menu.dishes
                .filter((dish) => dish.is_safe_for_user || showUnsafe)
                .map((dish) => (
                  <DishRow key={dish.dish_id} dish={dish} open={menu.restaurant.is_open} />
                ))}
            </ul>
          </>
        )}
      </Page>
      <TiffinCart />
    </main>
  );
}
