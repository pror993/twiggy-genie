import { useEffect, useState } from "react";

const FRAMES_TO_CATCH_UP = 40;
const MIN_CHARS_PER_FRAME = 2;

/**
 * Write text out steadily. Model providers deliver it in bursts, so painting it on arrival looks
 * like the reply appears all at once. Text present on first render is shown immediately.
 */
export function useSmoothText(text: string): string {
  const [shown, setShown] = useState(text.length);
  const [instant] = useState(() => window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  const behind = text.length - shown;

  useEffect(() => {
    if (instant || behind <= 0) return;
    const step = Math.max(MIN_CHARS_PER_FRAME, Math.ceil(behind / FRAMES_TO_CATCH_UP));
    const frame = requestAnimationFrame(() => setShown((count) => count + step));
    return () => cancelAnimationFrame(frame);
  }, [behind, instant]);

  return instant ? text : text.slice(0, shown);
}
