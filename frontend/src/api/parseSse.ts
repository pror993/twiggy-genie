export interface SseMessage {
  event: string;
  data: unknown;
}

/** Split buffered SSE text into complete messages and the unfinished remainder. */
export function parseSse(buffer: string): { messages: SseMessage[]; rest: string } {
  const blocks = buffer.split("\n\n");
  const rest = blocks.pop() ?? "";
  const messages = blocks.flatMap((block) => {
    const lines = block.split("\n");
    const field = (name: string) =>
      lines.find((line) => line.startsWith(`${name}: `))?.slice(name.length + 2);
    const event = field("event");
    const data = field("data");
    return event && data ? [{ event, data: JSON.parse(data) as unknown }] : [];
  });
  return { messages, rest };
}
