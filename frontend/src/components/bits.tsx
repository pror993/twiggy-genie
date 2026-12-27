import type { ReactNode } from "react";
import type { Restaurant, VegType } from "../api/types";

export const rupees = (amount: number) => `₹${amount.toLocaleString("en-IN")}`;

export const allergenName = (code: string) => code.replace("_", " ");

const VEG_LABEL: Record<VegType, string> = { veg: "Veg", egg: "Contains egg", nonveg: "Non-veg" };

/** The square-and-dot mark printed on every food packet in India. */
export function VegMark({ type }: { type: VegType }) {
  return <span className={`veg-mark ${type}`} role="img" aria-label={VEG_LABEL[type]} title={VEG_LABEL[type]} />;
}

export function Spice({ level }: { level: number }) {
  if (level === 0) return <span>Not spicy</span>;
  return (
    <span className="spice" role="img" aria-label={`Spice ${level} of 5`}>
      {Array.from({ length: level }, (_, i) => (
        <svg key={i} viewBox="0 0 12 18" aria-hidden="true">
          <path d="M6 4c5 1 5 8-2 13 1-4-3-12 2-13z" />
          <path className="stem" d="M6 4c0-2 1-3 3-3" />
        </svg>
      ))}
    </span>
  );
}

export const cuisineArt = (cuisine: string) =>
  `/art/${cuisine.toLowerCase().replaceAll(" ", "-")}.webp`;

export function RestaurantFacts({ restaurant, eta }: { restaurant: Restaurant; eta?: number | null }) {
  return (
    <p className="facts">
      <span>{restaurant.cuisine}</span>
      <span>★ {restaurant.rating.toFixed(1)}</span>
      {eta != null && <span>{eta} min</span>}
      <span>
        {restaurant.is_open
          ? `Open till ${restaurant.close_time}`
          : `Closed now, hours ${restaurant.open_time} to ${restaurant.close_time}`}
      </span>
    </p>
  );
}

export function Notice({ children, action }: { children: ReactNode; action?: ReactNode }) {
  return (
    <div className="notice" role="alert">
      <p>{children}</p>
      {action}
    </div>
  );
}

export const Loading = ({ what }: { what: string }) => (
  <p className="loading" role="status">
    Loading {what}…
  </p>
);
