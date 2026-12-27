import { apiFetch } from "./client";
import { parseSse, type SseMessage } from "./parseSse";

/** EventSource cannot send an Authorization header or a POST body, so read the stream by hand. */
export async function* streamSse(
  path: string,
  options?: Parameters<typeof apiFetch>[1],
): AsyncGenerator<SseMessage> {
  const response = await apiFetch(path, options);
  const reader = response.body!.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) return;
      const { messages, rest } = parseSse(buffer + value);
      buffer = rest;
      yield* messages;
    }
  } finally {
    await reader.cancel().catch(() => undefined);
  }
}
