import { useEffect, useState } from "react";

export type Shift = "day" | "night";
export type ShiftChoice = Shift | "auto";

const KEY = "twiggy.shift";
const DAY_STARTS = 6;
const NIGHT_STARTS = 18;

export function shiftAt(date: Date): Shift {
  const hour = date.getHours();
  return hour >= DAY_STARTS && hour < NIGHT_STARTS ? "day" : "night";
}

function savedChoice(): ShiftChoice {
  const saved = localStorage.getItem(KEY);
  return saved === "day" || saved === "night" ? saved : "auto";
}

const showShift = (shift: Shift) => {
  document.documentElement.dataset.shift = shift;
};

/** Set the shift before first paint, so a night visit doesn't open with a sunset. */
export function showSavedShift() {
  const choice = savedChoice();
  showShift(choice === "auto" ? shiftAt(new Date()) : choice);
}

/** Which shift the stall is on: the local clock's, unless the user has picked one. */
export function useShift() {
  const [choice, setChoice] = useState(savedChoice);
  const [clock, setClock] = useState(() => shiftAt(new Date()));
  const shift = choice === "auto" ? clock : choice;

  useEffect(() => {
    const timer = setInterval(() => setClock(shiftAt(new Date())), 60_000);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => showShift(shift), [shift]);

  function choose(next: ShiftChoice) {
    localStorage.setItem(KEY, next);
    setClock(shiftAt(new Date()));
    setChoice(next);
  }

  return { shift, choice, choose };
}
