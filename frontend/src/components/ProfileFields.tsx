import { useState } from "react";
import { ALLERGENS, CITIES, type City, type Diet, type ProfileInput } from "../api/types";
import { allergenName } from "./bits";

const DIETS: { value: Diet; label: string }[] = [
  { value: "veg", label: "Veg" },
  { value: "jain", label: "Jain" },
  { value: "eggetarian", label: "Eggetarian" },
  { value: "nonveg", label: "Non-veg" },
];

export const EMPTY_PROFILE: ProfileInput = {
  city: "Bengaluru",
  address: null,
  lat: null,
  lng: null,
  diet: "veg",
  allergens: [],
  budget: 500,
};

interface Props {
  value: ProfileInput;
  onChange: (next: ProfileInput) => void;
}

export function ProfileFields({ value, onChange }: Props) {
  const [locating, setLocating] = useState(false);
  const [locationError, setLocationError] = useState("");
  const set = (patch: Partial<ProfileInput>) => onChange({ ...value, ...patch });

  async function pinLocation() {
    setLocating(true);
    setLocationError("");
    try {
      const { coords } = await new Promise<GeolocationPosition>((resolve, reject) =>
        navigator.geolocation.getCurrentPosition(resolve, reject, { timeout: 10_000 }),
      );
      set({ lat: coords.latitude, lng: coords.longitude });
    } catch {
      setLocationError("Couldn't read your location. Allow location access and try again.");
    } finally {
      setLocating(false);
    }
  }

  return (
    <>
      <fieldset>
        <legend>What do you eat?</legend>
        <div className="chips">
          {DIETS.map(({ value: diet, label }) => (
            <label key={diet} className="chip">
              <input type="radio" name="diet" checked={value.diet === diet} onChange={() => set({ diet })} />
              {label}
            </label>
          ))}
        </div>
      </fieldset>

      <fieldset>
        <legend>Anything you're allergic to?</legend>
        <div className="chips">
          {ALLERGENS.map((allergen) => (
            <label key={allergen} className="chip">
              <input
                type="checkbox"
                checked={value.allergens.includes(allergen)}
                onChange={(event) =>
                  set({
                    allergens: event.target.checked
                      ? [...value.allergens, allergen]
                      : value.allergens.filter((code) => code !== allergen),
                  })
                }
              />
              {allergenName(allergen)}
            </label>
          ))}
        </div>
      </fieldset>

      <div className="field-row">
        <label className="field">
          City
          <select value={value.city} onChange={(event) => set({ city: event.target.value as City, lat: null, lng: null })}>
            {CITIES.map((city) => (
              <option key={city}>{city}</option>
            ))}
          </select>
        </label>
        <label className="field">
          Usual budget (₹)
          <input
            type="number"
            required
            min={1}
            max={100000}
            value={value.budget || ""}
            onChange={(event) => set({ budget: event.target.valueAsNumber || 0 })}
          />
        </label>
      </div>

      <label className="field">
        Delivery address
        <input
          autoComplete="street-address"
          value={value.address ?? ""}
          placeholder="Flat, street, area"
          onChange={(event) => set({ address: event.target.value || null })}
        />
      </label>

      <div className="location">
        {value.lat === null ? (
          <button type="button" disabled={locating} onClick={() => void pinLocation()}>
            {locating ? "Finding you…" : "Use my current location"}
          </button>
        ) : (
          <button type="button" onClick={() => set({ lat: null, lng: null })}>
            Remove pinned location
          </button>
        )}
        <p>{locationError || (value.lat === null ? "Needed for delivery times." : "Location pinned.")}</p>
      </div>
    </>
  );
}
