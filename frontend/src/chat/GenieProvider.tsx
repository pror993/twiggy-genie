import { useQueryClient } from "@tanstack/react-query";
import { createContext, use, useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { api, ApiError } from "../api/client";
import { cartQuery, orderQuery, ordersQuery } from "../api/queries";
import { streamSse } from "../api/sse";
import type { ChatEvent, ChatHistory } from "../api/types";
import { applyEvent, newTurn, turnsFromHistory, type Turn } from "./turns";

const THREAD_KEY = "twiggy.thread";

interface Genie {
  turns: Turn[];
  busy: boolean;
  send: (message: string) => void;
  stop: () => void;
  reset: () => void;
}

const GenieContext = createContext<Genie | null>(null);

export function useGenie() {
  const genie = use(GenieContext);
  if (!genie) throw new Error("useGenie needs a GenieProvider");
  return genie;
}

/** Owns the conversation above the router, so a reply keeps streaming while the user browses. */
export function GenieProvider({ children }: { children: ReactNode }) {
  const client = useQueryClient();
  const [turns, setTurns] = useState<Turn[]>([]);
  const [busy, setBusy] = useState(false);
  const inFlight = useRef<AbortController | null>(null);

  const updateLast = useCallback(
    (change: (turn: Turn) => Turn) =>
      setTurns((all) => (all.length ? all.with(-1, change(all.at(-1)!)) : all)),
    [],
  );

  useEffect(() => {
    const threadId = localStorage.getItem(THREAD_KEY);
    if (!threadId) return;
    const abort = new AbortController();
    api<ChatHistory>(`/api/chat/${encodeURIComponent(threadId)}`, { signal: abort.signal })
      .then((history) => setTurns((now) => (now.length ? now : turnsFromHistory(history))))
      .catch((error) => {
        // The server keeps threads for a limited time; a missing one just means starting fresh.
        if (error instanceof ApiError && error.status === 404) localStorage.removeItem(THREAD_KEY);
      });
    return () => abort.abort();
  }, []);

  useEffect(() => () => inFlight.current?.abort(), []);

  const receive = useCallback(
    (message: ChatEvent) => {
      if (message.event === "session") localStorage.setItem(THREAD_KEY, message.data.thread_id);
      if (message.event === "cart_updated") client.setQueryData(cartQuery.queryKey, message.data);
      if (message.event === "order_placed") {
        client.setQueryData(orderQuery(message.data.order_id).queryKey, message.data);
        void client.invalidateQueries({ queryKey: ordersQuery.queryKey, exact: true });
      }
      updateLast((turn) => applyEvent(turn, message));
    },
    [client, updateLast],
  );

  const send = useCallback(
    async (message: string) => {
      if (inFlight.current) return;
      const abort = new AbortController();
      inFlight.current = abort;
      setBusy(true);
      setTurns((all) => [...all, newTurn(message)]);

      const stream = async (threadId: string | null) => {
        const body = { message, thread_id: threadId };
        let finished = false;
        for await (const event of streamSse("/api/chat", { method: "POST", body, signal: abort.signal })) {
          receive(event as ChatEvent);
          finished ||= event.event === "done";
        }
        if (!finished) throw new ApiError(0, "STREAM_CUT", "The connection dropped mid-reply. Send that again.");
      };

      try {
        const threadId = localStorage.getItem(THREAD_KEY);
        try {
          await stream(threadId);
        } catch (error) {
          if (!threadId || !(error instanceof ApiError) || error.status !== 404) throw error;
          localStorage.removeItem(THREAD_KEY);
          await stream(null);
        }
      } catch (error) {
        const text = abort.signal.aborted
          ? "Stopped. Check your tiffin before asking again."
          : error instanceof ApiError
            ? error.message
            : "Something broke mid-reply. Send that again.";
        updateLast((turn) => ({ ...turn, error: text }));
        // The turn may have changed the cart or placed an order before it was cut off.
        void client.invalidateQueries({ queryKey: cartQuery.queryKey });
        void client.invalidateQueries({ queryKey: ordersQuery.queryKey });
      } finally {
        updateLast((turn) => ({ ...turn, streaming: false }));
        inFlight.current = null;
        setBusy(false);
      }
    },
    [client, receive, updateLast],
  );

  const stop = useCallback(() => inFlight.current?.abort(), []);

  const reset = useCallback(() => {
    if (inFlight.current) return;
    localStorage.removeItem(THREAD_KEY);
    setTurns([]);
  }, []);

  return <GenieContext value={{ turns, busy, send, stop, reset }}>{children}</GenieContext>;
}

export const forgetThread = () => localStorage.removeItem(THREAD_KEY);
