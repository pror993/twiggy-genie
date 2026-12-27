import { useSyncExternalStore } from "react";

export interface Session {
  token: string;
  refreshToken: string | null;
}

const KEY = "twiggy.session";
const listeners = new Set<() => void>();

function read(): Session | null {
  const raw = localStorage.getItem(KEY);
  if (!raw) return null;
  try {
    return JSON.parse(raw) as Session;
  } catch {
    localStorage.removeItem(KEY);
    return null;
  }
}

let current = read();

function publish(next: Session | null) {
  current = next;
  listeners.forEach((notify) => notify());
}

// Another tab may rotate the refresh token or log out; a stale copy here would be rejected.
window.addEventListener("storage", (event) => {
  if (event.key === KEY || event.key === null) publish(read());
});

export const getSession = () => current;

export function setSession(next: Session | null) {
  if (next) localStorage.setItem(KEY, JSON.stringify(next));
  else localStorage.removeItem(KEY);
  publish(next);
}

export function useSession() {
  return useSyncExternalStore((notify) => {
    listeners.add(notify);
    return () => listeners.delete(notify);
  }, getSession);
}
