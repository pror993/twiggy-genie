import { useQuery } from "@tanstack/react-query";
import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import Markdown from "react-markdown";
import { profileQuery } from "../api/queries";
import { rupees } from "../components/bits";
import { OrderTracker } from "../components/OrderTracker";
import { TiffinCart } from "../components/TiffinCart";
import type { Shift } from "../scene/shift";
import { Bill } from "./Bill";
import { useGenie } from "./GenieProvider";
import { describeStep, type Step, type Turn } from "./turns";
import { useSmoothText } from "./useSmoothText";

const GREETING: Record<Shift, { title: string; line: string }> = {
  day: { title: "Garma garam! What are we eating?", line: "Sheru's on the day shift. Shh, Twiggy's asleep upstairs." },
  night: { title: "Still up? Let's find you something.", line: "Twiggy's on the night shift. Sheru's done for the day." },
};

const IDEAS: Record<Shift, string[]> = {
  day: ["Something spicy that arrives in 30 minutes", "The best-rated lunch under ₹300", "Kuch halka sa khana hai"],
  night: ["Dinner that isn't too spicy", "Something quick under ₹300", "Jaldi se kuch khana hai"],
};

function Steps({ steps }: { steps: Step[] }) {
  return (
    <ol className="steps">
      {steps.map((step, index) => (
        <li key={index} className={step.state}>
          <details>
            <summary>{describeStep(step)}</summary>
            {step.detail && <p>{step.detail}</p>}
            <p>
              <code>
                {step.tool}({JSON.stringify(step.args)})
              </code>
              {step.latencyMs !== undefined && ` took ${(step.latencyMs / 1000).toFixed(1)}s`}
            </p>
          </details>
        </li>
      ))}
    </ol>
  );
}

function TurnView({ turn, isLast, onSend }: { turn: Turn; isLast: boolean; onSend: (text: string) => void }) {
  const reply = useSmoothText(turn.reply);
  // Cards wait for the text above them, so their buttons don't move while it is being written.
  const written = reply.length === turn.reply.length;

  return (
    <article className="turn">
      <p className="said">{turn.user}</p>
      {turn.steps.length > 0 && <Steps steps={turn.steps} />}
      {reply && (
        <div className="reply">
          {/* Replies can quote restaurant text, so links and images are never rendered. */}
          <Markdown disallowedElements={["a", "img"]} unwrapDisallowed>
            {reply}
          </Markdown>
        </div>
      )}
      {turn.streaming && !turn.reply && turn.steps.length === 0 && <p className="thinking">Genie is thinking…</p>}
      {written && turn.preview && <Bill bill={turn.preview} current={isLast && !turn.streaming} onSend={onSend} />}
      {written && turn.order && <OrderTracker orderId={turn.order.order_id} linked />}
      {turn.error && (
        <p className="turn-error" role="alert">
          {turn.error}
        </p>
      )}
    </article>
  );
}

function Composer({ onSend }: { onSend: (message: string) => void }) {
  const { busy, stop } = useGenie();
  const [text, setText] = useState("");

  function submit() {
    const message = text.trim();
    if (!message || busy) return;
    onSend(message);
    setText("");
  }

  function onKeyDown(event: KeyboardEvent) {
    // isComposing: Enter also accepts a Hindi keyboard suggestion, which must not send.
    if (event.key !== "Enter" || event.shiftKey || event.nativeEvent.isComposing) return;
    event.preventDefault();
    submit();
  }

  return (
    <form
      className="composer"
      onSubmit={(event) => {
        event.preventDefault();
        submit();
      }}
    >
      <label className="visually-hidden" htmlFor="message">
        Message Genie
      </label>
      <textarea
        id="message"
        rows={1}
        maxLength={4000}
        placeholder="What are you craving?"
        value={text}
        onChange={(event) => setText(event.target.value)}
        onKeyDown={onKeyDown}
      />
      {busy ? (
        <button type="button" onClick={stop}>
          Stop
        </button>
      ) : (
        <button className="primary" disabled={!text.trim()}>
          Send
        </button>
      )}
    </form>
  );
}

export function ChatPage({ shift }: { shift: Shift }) {
  const { turns, busy, send, reset } = useGenie();
  const { data: profile } = useQuery(profileQuery);
  const log = useRef<HTMLDivElement>(null);
  const content = useRef<HTMLDivElement>(null);
  const pinned = useRef(true);

  const started = turns.length > 0;

  // Follow new text only while the reader is already at the bottom.
  useEffect(() => {
    if (!started) return;
    const observer = new ResizeObserver(() => {
      if (pinned.current) log.current?.scrollTo({ top: log.current.scrollHeight });
    });
    observer.observe(content.current!);
    return () => observer.disconnect();
  }, [started]);

  function sendAndFollow(message: string) {
    pinned.current = true;
    send(message);
  }

  return (
    <main className="stall">
      <section className="pane chat" aria-label="Chat with Genie">
        <div
          className="chat-log"
          ref={log}
          onScroll={({ currentTarget: el }) => {
            pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
          }}
        >
          <div className="turns" ref={content}>
            {turns.length === 0 ? (
              <div className="welcome">
                <h1>{GREETING[shift].title}</h1>
                <p>{GREETING[shift].line}</p>
                <ul className="ideas">
                  {IDEAS[shift].map((idea) => (
                    <li key={idea}>
                      <button onClick={() => sendAndFollow(idea)}>{idea}</button>
                    </li>
                  ))}
                </ul>
                {profile && (
                  <p className="welcome-profile">
                    Genie already knows your diet, your allergens and your {rupees(profile.budget)} budget.
                  </p>
                )}
              </div>
            ) : (
              turns.map((turn, index) => (
                <TurnView key={turn.id} turn={turn} isLast={index === turns.length - 1} onSend={sendAndFollow} />
              ))
            )}
          </div>
        </div>
        <Composer onSend={sendAndFollow} />
        {turns.length > 0 && !busy && (
          <button className="quiet new-chat" onClick={reset}>
            Start a new chat
          </button>
        )}
      </section>
      <TiffinCart />
    </main>
  );
}
