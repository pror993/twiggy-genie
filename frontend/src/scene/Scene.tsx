import { Sheru } from "./Sheru";
import { Twiggy } from "./Twiggy";

/**
 * The street corner behind every screen. Nothing is swapped between shifts: the sun and moon
 * share one wheel, the posters stay up, and whichever animal is off duty sleeps where it sat.
 */
export function Scene() {
  return (
    <div className="scene" aria-hidden="true">
      <div className="scene-wall" />
      <div className="scene-stars" />
      <div className="scene-wheel">
        <div className="orb orb-sun" />
        <div className="orb orb-moon" />
      </div>
      <div className="scene-bulbs" />
      <Sheru />
      <Twiggy />
      <div className="scene-counter">
        <span>भूख लगी है?</span>
        <span>Bhook OK Please</span>
        <span>गरमा गरम</span>
      </div>
    </div>
  );
}
