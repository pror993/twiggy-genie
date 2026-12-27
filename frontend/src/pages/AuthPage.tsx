import { useMutation } from "@tanstack/react-query";
import { useState } from "react";
import { api } from "../api/client";
import { profileQuery, queryClient } from "../api/queries";
import { setSession } from "../api/session";
import type { AuthResponse, ProfileInput } from "../api/types";
import { Notice } from "../components/bits";
import { EMPTY_PROFILE, ProfileFields } from "../components/ProfileFields";
import type { Shift } from "../scene/shift";

const POSTER: Record<Shift, { title: string; line: string }> = {
  day: { title: "Bhookh lagi hai?", line: "Say what you're craving. Genie finds it, checks it's safe for you, and packs the tiffin." },
  night: { title: "Neend nahi, bhookh hai", line: "The street's asleep but the stall isn't. Say what you're craving and Genie will find it." },
};

export function AuthPage({ shift }: { shift: Shift }) {
  const [mode, setMode] = useState<"login" | "signup">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [profile, setProfile] = useState<ProfileInput>(EMPTY_PROFILE);
  const signingUp = mode === "signup";

  const enter = useMutation({
    mutationFn: () =>
      api<AuthResponse>(`/api/auth/${mode}`, {
        method: "POST",
        body: { email, password, ...(signingUp ? profile : {}) },
      }),
    onSuccess: ({ token, refresh_token, user }) => {
      if (!token) {
        setMode("login");
        return;
      }
      // A different person may be logging in after an expired session.
      queryClient.clear();
      queryClient.setQueryData(profileQuery.queryKey, user);
      setSession({ token, refreshToken: refresh_token });
    },
  });

  return (
    <main className={signingUp ? "stall entry signup" : "stall entry"}>
      <div className="film-poster">
        <h1>{POSTER[shift].title}</h1>
        <p>{POSTER[shift].line}</p>
      </div>
      <form
        className={signingUp ? "pane paper sheet paired" : "pane paper sheet"}
        onSubmit={(event) => {
          event.preventDefault();
          enter.mutate();
        }}
      >
        <h2>{signingUp ? "Create your account" : "Log in"}</h2>
        {enter.data?.email_confirmation_required && (
          <p className="notice" role="status">
            We sent a link to {email}. Open it to confirm your email, then log in.
          </p>
        )}
        <label className="field">
          Email
          <input type="email" required autoComplete="email" value={email} onChange={(e) => setEmail(e.target.value)} />
        </label>
        <label className="field">
          Password
          <input
            type="password"
            required
            minLength={signingUp ? 6 : 1}
            autoComplete={signingUp ? "new-password" : "current-password"}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
          />
        </label>
        {signingUp && <ProfileFields value={profile} onChange={setProfile} />}
        {enter.error && <Notice>{enter.error.message}</Notice>}
        <button className="primary" disabled={enter.isPending}>
          {enter.isPending ? "One moment…" : signingUp ? "Create account" : "Log in"}
        </button>
        <button
          type="button"
          className="quiet"
          onClick={() => {
            enter.reset();
            setMode(signingUp ? "login" : "signup");
          }}
        >
          {signingUp ? "I already have an account" : "New here? Create an account"}
        </button>
      </form>
    </main>
  );
}
