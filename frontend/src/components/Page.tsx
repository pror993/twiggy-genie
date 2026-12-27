import { useLayoutEffect, useRef, type ReactNode } from "react";
import { useLocation } from "react-router";

const scrollPositions = new Map<string, number>();

/**
 * A framed screen that scrolls inside its own frame, so the stall around it stays still.
 * The browser only restores window scrolling, so going back restores the position here.
 */
export function Page({ children, paper = false }: { children: ReactNode; paper?: boolean }) {
  const { key } = useLocation();
  const page = useRef<HTMLElement>(null);

  useLayoutEffect(() => {
    // Focus lets the arrow and Page Down keys scroll the frame straight away.
    page.current!.focus({ preventScroll: true });
    page.current!.scrollTop = scrollPositions.get(key) ?? 0;
    // Only a new visit should move focus or scroll; filter changes replace the key in place.
  }, []);

  return (
    <section
      ref={page}
      tabIndex={-1}
      className={paper ? "pane page paper" : "pane page"}
      onScroll={(event) => scrollPositions.set(key, event.currentTarget.scrollTop)}
    >
      {children}
    </section>
  );
}
