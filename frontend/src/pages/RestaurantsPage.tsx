import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router";
import { cuisinesQuery, restaurantsQuery } from "../api/queries";
import { cuisineArt, Loading, Notice, RestaurantFacts, rupees } from "../components/bits";
import { Page } from "../components/Page";
import { TiffinCart } from "../components/TiffinCart";

const LIMITS = [
  { name: "max_price", label: "Price", options: [["200", "Under ₹200"], ["300", "Under ₹300"], ["500", "Under ₹500"]] },
  { name: "min_rating", label: "Rating", options: [["4", "4.0 and up"], ["4.5", "4.5 and up"]] },
  { name: "max_eta_minutes", label: "Delivery", options: [["30", "Within 30 min"], ["45", "Within 45 min"], ["60", "Within 1 hour"]] },
] as const;

export function RestaurantsPage() {
  // Filters live in the URL under the API's own names, so the search string is the request.
  const [params, setParams] = useSearchParams();
  const { data, error, isPlaceholderData, refetch } = useQuery({
    ...restaurantsQuery(params.toString()),
    placeholderData: keepPreviousData,
  });

  const { data: cuisines = [] } = useQuery(cuisinesQuery);
  const cuisine = params.get("cuisine") ?? "";
  // Keep a chosen cuisine listed while options load, or if a shared link names one from another city.
  const cuisineOptions = !cuisine || cuisines.includes(cuisine) ? cuisines : [cuisine, ...cuisines];

  function setFilter(name: string, value: string) {
    setParams(
      (now) => {
        if (value) now.set(name, value);
        else now.delete(name);
        return now;
      },
      { replace: true },
    );
  }

  return (
    <main className="stall">
      <Page>
        <h1>Restaurants</h1>
        <form
          className="filters"
          role="search"
          onSubmit={(event) => {
            event.preventDefault();
            setFilter("query", String(new FormData(event.currentTarget).get("query")).trim());
          }}
        >
          <label className="field search">
            Dish or restaurant
            <input name="query" type="search" defaultValue={params.get("query") ?? ""} placeholder="Masala dosa" />
          </label>
          <button>Search</button>
          <label className="field">
            Cuisine
            <select value={cuisine} onChange={(e) => setFilter("cuisine", e.target.value)}>
              <option value="">Any</option>
              {cuisineOptions.map((option) => (
                <option key={option}>{option}</option>
              ))}
            </select>
          </label>
          {LIMITS.map(({ name, label, options }) => (
            <label key={name} className="field">
              {label}
              <select value={params.get(name) ?? ""} onChange={(e) => setFilter(name, e.target.value)}>
                <option value="">Any</option>
                {options.map(([value, text]) => (
                  <option key={value} value={value}>
                    {text}
                  </option>
                ))}
              </select>
            </label>
          ))}
          <label className="check">
            <input
              type="checkbox"
              checked={params.get("include_closed") === "true"}
              onChange={(e) => setFilter("include_closed", e.target.checked ? "true" : "")}
            />
            Show closed
          </label>
        </form>

        {error && <Notice action={<button onClick={() => void refetch()}>Try again</button>}>{error.message}</Notice>}
        {!data && !error && <Loading what="restaurants" />}
        {data?.note && <p className="hint">Pin your location in Profile to see exact delivery times.</p>}
        {data?.restaurants.length === 0 && (
          <Notice action={<button onClick={() => setParams({})}>Clear filters</button>}>
            Nothing safe for you matches these filters.
          </Notice>
        )}
        <ul className="matchboxes" aria-busy={isPlaceholderData}>
          {data?.restaurants.map((restaurant) => (
            <li key={restaurant.id} className={restaurant.is_open ? "" : "closed"}>
              <img src={cuisineArt(restaurant.cuisine)} alt="" loading="lazy" />
              <div>
                <h2>
                  <Link to={`/restaurants/${restaurant.id}`}>{restaurant.name}</Link>
                </h2>
                <RestaurantFacts restaurant={restaurant} eta={restaurant.eta_minutes} />
                <p>
                  {restaurant.sample_safe_dishes
                    .slice(0, 2)
                    .map((dish) => `${dish.name} ${rupees(dish.price_inr)}`)
                    .join(", ")}
                </p>
              </div>
            </li>
          ))}
        </ul>
      </Page>
      <TiffinCart />
    </main>
  );
}
