import type { ChatEvent, ChatHistory, Order, OrderPreview } from "../api/types";

export interface Step {
  tool: string;
  args: Record<string, unknown>;
  state: "running" | "ok" | "blocked";
  detail?: string;
  latencyMs?: number;
}

export interface Turn {
  id: string;
  user: string;
  reply: string;
  steps: Step[];
  preview?: OrderPreview;
  order?: Order;
  error?: string;
  streaming: boolean;
}

export const newTurn = (user: string): Turn => ({
  id: crypto.randomUUID(),
  user,
  reply: "",
  steps: [],
  streaming: true,
});

/** History holds text only, so restored turns have no steps, bill, or order card. */
export function turnsFromHistory({ messages }: ChatHistory): Turn[] {
  const turns: Turn[] = [];
  for (const { role, content } of messages) {
    const last = turns.at(-1);
    if (role === "user") turns.push({ ...newTurn(content), streaming: false });
    else if (last) last.reply = content;
  }
  return turns;
}

/** Fold one stream event into the turn it belongs to. */
export function applyEvent(turn: Turn, { event, data }: ChatEvent): Turn {
  switch (event) {
    case "text_delta":
      return { ...turn, reply: turn.reply + data.content };
    case "tool_start":
      return {
        ...turn,
        // Text before and after a tool call comes from separate model messages.
        reply: turn.reply && `${turn.reply.trimEnd()}\n\n`,
        steps: [...turn.steps, { tool: data.tool, args: data.args, state: "running" }],
      };
    case "tool_result": {
      // Tools run one at a time, so a result always answers the latest step.
      const steps = turn.steps.with(-1, {
        ...turn.steps.at(-1)!,
        state: data.ok ? "ok" : "blocked",
        detail: data.ok ? data.summary : data.data.message,
        latencyMs: data.latency_ms,
      });
      if (!data.ok) return { ...turn, steps };
      if (data.tool === "preview_order") {
        return { ...turn, steps, preview: data.data as unknown as OrderPreview };
      }
      return data.tool === "add_to_cart" ? { ...turn, steps, preview: undefined } : { ...turn, steps };
    }
    case "guardrail_triggered":
      // Service-level blocks also arrive as a failed tool_result; policy blocks only arrive here.
      return data.layer === "policy_gate"
        ? {
            ...turn,
            steps: [
              ...turn.steps,
              { tool: "place_order", args: {}, state: "blocked", detail: data.message },
            ],
          }
        : turn;
    case "order_placed":
      return { ...turn, order: data, preview: undefined };
    case "error":
      return { ...turn, error: data.message };
    default:
      return turn;
  }
}

const quoted = (value: unknown) => (value ? `“${String(value)}”` : "");

/** Say what a tool call is doing in the customer's words. */
export function describeStep({ tool, args, state }: Step): string {
  if (state === "blocked") return tool === "place_order" ? "Held the order back" : "Stopped by a safety check";
  const busy = state === "running";
  switch (tool) {
    case "search_restaurants": {
      const what = quoted(args.query ?? args.cuisine) || "something that fits";
      return `${busy ? "Looking" : "Looked"} for ${what}`;
    }
    case "get_menu":
      return busy ? "Reading a menu" : "Read a menu";
    case "add_to_cart":
      return busy ? "Packing the tiffin" : "Updated the tiffin";
    case "view_cart":
      return busy ? "Checking the tiffin" : "Checked the tiffin";
    case "preview_order":
      return busy ? "Writing the bill" : "Wrote the bill";
    case "place_order":
      return busy ? "Placing the order" : "Placed the order";
    case "track_order":
      return busy ? "Finding your order" : "Found your order";
    case "cancel_order":
      return busy ? "Cancelling the order" : "Cancelled the order";
    default:
      return tool.replaceAll("_", " ");
  }
}
