# Twiggy Genie web app

React, TypeScript and Vite. All data comes from the Twiggy Commerce API.

```sh
npm install
npm run dev      # http://localhost:5173, expects the API on http://localhost:8000
npm test
npm run build    # type-checks, then writes dist/
```

Set `VITE_API_URL` at build time to use another API origin (see `.env.example`). That API must list
this app's origin in `CORS_ALLOW_ORIGINS`. The host must serve `index.html` for unknown paths.

| Folder | Holds |
| --- | --- |
| `src/api` | Types, session and token refresh, fetch and SSE clients, queries |
| `src/chat` | The conversation: stream events folded into turns, and how a turn is shown |
| `src/scene` | The street behind every screen, and the day and night shifts |
| `src/pages`, `src/components` | The other screens and shared pieces |

Orders are only placed through chat. The bill's button sends "Yes, place the order." as a normal
message, so the server's confirmation checks apply to it like any other reply.

Artwork sources are listed in [CREDITS.md](CREDITS.md).
