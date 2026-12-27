import { Link, NavLink } from "react-router";
import type { ShiftChoice } from "../scene/shift";

const SHIFTS: { value: ShiftChoice; label: string; icon: string }[] = [
  { value: "day", label: "Day", icon: "M12 7a5 5 0 100 10 5 5 0 000-10zM12 1v3M12 20v3M1 12h3M20 12h3M4 4l2 2M18 18l2 2M4 20l2-2M18 6l2-2" },
  { value: "auto", label: "Follow the clock", icon: "M12 3a9 9 0 100 18 9 9 0 000-18zM12 7v5l4 2" },
  { value: "night", label: "Night", icon: "M20 14A8.5 8.5 0 0110 4a8.5 8.5 0 1010 10z" },
];

interface Props {
  signedIn: boolean;
  choice: ShiftChoice;
  onChoose: (choice: ShiftChoice) => void;
}

export function Header({ signedIn, choice, onChoose }: Props) {
  return (
    <header className="awning">
      <div className="awning-row">
        <Link to="/" className="signboard">
          Twiggy Genie
        </Link>
        {signedIn && (
          <nav aria-label="Main">
            <NavLink to="/" end>
              Genie
            </NavLink>
            <NavLink to="/restaurants">Restaurants</NavLink>
            <NavLink to="/orders">Orders</NavLink>
            <NavLink to="/profile">Profile</NavLink>
          </nav>
        )}
        <fieldset className="shift-switch">
          <legend className="visually-hidden">Day or night</legend>
          {SHIFTS.map(({ value, label, icon }) => (
            <label key={value} title={label}>
              <input
                type="radio"
                name="shift"
                checked={choice === value}
                onChange={() => onChoose(value)}
              />
              <svg viewBox="0 0 24 24" aria-hidden="true">
                <path d={icon} />
              </svg>
              <span className="visually-hidden">{label}</span>
            </label>
          ))}
        </fieldset>
      </div>
    </header>
  );
}
