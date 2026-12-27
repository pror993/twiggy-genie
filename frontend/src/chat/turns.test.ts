import { describe, expect, it } from "vitest";
import { parseSse } from "../api/parseSse";
import type { ChatEvent } from "../api/types";
import { shiftAt } from "../scene/shift";
import { applyEvent, newTurn, turnsFromHistory, type Turn } from "./turns";

const play = (events: ChatEvent[]) => events.reduce<Turn>(applyEvent, newTurn("hi"));
const start = (tool: string): ChatEvent => ({ event: "tool_start", data: { tool, args: {} } });
const ok = (tool: string, data = {}): ChatEvent => ({
  event: "tool_result",
  data: { tool, ok: true, summary: "fine", latency_ms: 5, data },
});

describe("parseSse", () => {
  it("keeps an unfinished message for the next chunk", () => {
    const { messages, rest } = parseSse('event: a\ndata: {"n":1}\n\nevent: b\nda');
    expect(messages).toEqual([{ event: "a", data: { n: 1 } }]);
    expect(rest).toBe("event: b\nda");
  });

  it("ignores keepalive comments", () => {
    expect(parseSse(": keepalive\n\n")).toEqual({ messages: [], rest: "" });
  });
});

describe("applyEvent", () => {
  it("separates text written before and after a tool call", () => {
    const text = (content: string): ChatEvent => ({ event: "text_delta", data: { content } });
    const turn = play([text("Looking."), start("get_menu"), ok("get_menu"), text("Found it.")]);
    expect(turn.reply).toBe("Looking.\n\nFound it.");
    expect(turn.steps).toMatchObject([{ tool: "get_menu", state: "ok" }]);
  });

  it("drops the bill once the cart changes or the order is placed", () => {
    const billed = [start("preview_order"), ok("preview_order", { confirmation_id: "c" })];
    expect(play(billed).preview?.confirmation_id).toBe("c");
    expect(play([...billed, start("add_to_cart"), ok("add_to_cart")]).preview).toBeUndefined();
  });

  it("shows a service block once and a policy block at all", () => {
    const block = (layer: string): ChatEvent => ({
      event: "guardrail_triggered",
      data: { layer, code: "X", message: "no" },
    });
    const service = play([
      start("add_to_cart"),
      block("mcp_service"),
      {
        event: "tool_result",
        data: { tool: "add_to_cart", ok: false, summary: "", latency_ms: 1, data: { error_code: "X", message: "no" } },
      },
    ]);
    expect(service.steps).toHaveLength(1);
    expect(service.steps[0]).toMatchObject({ state: "blocked", detail: "no" });
    expect(play([block("policy_gate")]).steps).toHaveLength(1);
  });
});

it("rebuilds turns from history", () => {
  const turns = turnsFromHistory({
    thread_id: "t",
    messages: [
      { role: "user", content: "a" },
      { role: "assistant", content: "b" },
      { role: "user", content: "c" },
    ],
  });
  expect(turns.map((t) => [t.user, t.reply, t.streaming])).toEqual([
    ["a", "b", false],
    ["c", "", false],
  ]);
});

it("changes shift at six", () => {
  const at = (hour: number) => shiftAt(new Date(2026, 0, 1, hour));
  expect([5, 6, 17, 18].map(at)).toEqual(["night", "day", "day", "night"]);
});
