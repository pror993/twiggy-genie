import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { profileQuery, useSaveProfile } from "../api/queries";
import { setSession } from "../api/session";
import type { Profile, ProfileInput } from "../api/types";
import { forgetThread } from "../chat/GenieProvider";
import { Loading, Notice } from "../components/bits";
import { Page } from "../components/Page";
import { ProfileFields } from "../components/ProfileFields";

const editable = ({ city, address, lat, lng, diet, allergens, budget }: Profile): ProfileInput => ({
  city,
  address,
  lat,
  lng,
  diet,
  allergens,
  budget,
});

function ProfileForm({ profile }: { profile: Profile }) {
  const [draft, setDraft] = useState(() => editable(profile));
  const save = useSaveProfile();

  return (
    <form
      className="sheet paired"
      onSubmit={(event) => {
        event.preventDefault();
        save.mutate(draft);
      }}
    >
      <ProfileFields
        value={draft}
        onChange={(next) => {
          save.reset();
          setDraft(next);
        }}
      />
      {save.error && <Notice>{save.error.message}</Notice>}
      <button className="primary" disabled={save.isPending}>
        Save profile
      </button>
      {save.isSuccess && <p role="status">Profile saved. Genie will use it from your next message.</p>}
    </form>
  );
}

export function ProfilePage() {
  const { data: profile, error, refetch } = useQuery(profileQuery);

  function logOut() {
    forgetThread();
    setSession(null);
  }

  return (
    <main className="stall">
      <Page paper>
        <h1>Your profile</h1>
        <p>Genie never adds a dish that breaks your diet or contains your allergens.</p>
        {error && <Notice action={<button onClick={() => void refetch()}>Try again</button>}>{error.message}</Notice>}
        {!profile && !error && <Loading what="your profile" />}
        {profile && <ProfileForm key={profile.id} profile={profile} />}
        <button className="quiet" onClick={logOut}>
          Log out
        </button>
      </Page>
    </main>
  );
}
