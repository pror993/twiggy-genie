# Twiggy Genie

Tell Genie what you feel like eating. It finds food that fits your diet, allergies, budget and time,
shows you the bill, and orders only after you say yes.

The same ordering tools are open to other AI assistants, so you can also order from any app that
supports MCP (the common standard for giving assistants tools).

| | |
| --- | --- |
| Web app | https://twiggy-genie-web-491749969936.europe-west3.run.app |
| API | https://twiggy-genie-api-491749969936.europe-west3.run.app |
| MCP address | https://twiggy-genie-api-491749969936.europe-west3.run.app/mcp |
| How it works inside | [ARCHITECTURE.md](ARCHITECTURE.md) |

## Get a test token

```sh
curl -X POST https://twiggy-genie-api-491749969936.europe-west3.run.app/api/eval/token \
  -H 'Content-Type: application/json' \
  -d '{"diet":"veg","allergens":["peanut"],"city":"Bengaluru","budget":500}'
```

This creates a new test user and returns `{"token": "..."}`. The token lasts one hour.

- `diet`: `veg`, `jain`, `eggetarian` or `nonveg`
- `allergens`: any of `dairy`, `egg`, `gluten`, `peanut`, `shellfish`, `soy`, `tree_nut`
- `city`: Bengaluru, Chennai, Delhi, Hyderabad, Mumbai or Pune

Test users get a placeholder address in the middle of their city, because the request has no address.

## Connect an AI assistant

**MCP Inspector:** run `npx @modelcontextprotocol/inspector`, choose *Streamable HTTP*, enter the MCP
address above, and add the header `Authorization: Bearer YOUR_TOKEN`.

**Cursor**, in `.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "twiggy": {
      "url": "https://twiggy-genie-api-491749969936.europe-west3.run.app/mcp",
      "headers": { "Authorization": "Bearer YOUR_TOKEN" }
    }
  }
}
```

**Claude Code:**

```sh
claude mcp add --transport http twiggy \
  https://twiggy-genie-api-491749969936.europe-west3.run.app/mcp \
  --header "Authorization: Bearer YOUR_TOKEN"
```

Our automated tests use the official MCP Python client. The setups above follow each app's
settings format; we have not recorded a full order from each of them.

| Tool | What it does |
| --- | --- |
| `search_restaurants` | Finds open restaurants with dishes that are safe for this user |
| `get_menu` | Shows a menu and marks which dishes are safe |
| `add_to_cart` | Adds, changes or removes a dish |
| `view_cart` | Shows the cart |
| `preview_order` | Shows the final bill and returns a confirmation id, valid for 10 minutes |
| `place_order` | Orders, but only with that confirmation id |
| `track_order` | Shows where the order is |
| `cancel_order` | Cancels, until the kitchen starts preparing |

## What is built

| Brief | Status |
| --- | --- |
| **M1** Accounts and profile | Sign up, log in, and save address, diet, allergies and budget. Carts and orders are private to each user. |
| **M2** Food API | Search by cuisine, diet, price, rating, spice and delivery time; menus; carts; and orders that move from placed to delivered. Closed restaurants cannot take orders. |
| **M3** MCP server | All 8 tools, with a separate login per user. Inputs have a defined type for each field. Outputs are only described as a general object, which is a [known gap](ARCHITECTURE.md#known-gaps). |
| **M4** Genie | Understands follow-ups such as "make it two", asks when a request is unclear, and waits for a yes. |
| **M5** Safety rules in code | Allergies, diet, a second check above ₹2,000, and protection from instructions hidden in restaurant text. |
| **M6** Evals | A script that runs the 40 sample requests, results below. |
| **G1** Live replies | Replies appear as they are written, with each tool call shown. |
| **G2** Memory | Genie sees your most-ordered dishes that are still safe and available. |
| **G3** Live tracking | Order status updates by itself inside the chat. |
| **Bonus** Hinglish | "Jaldi se kuch teekha khana hai, 300 ke andar" gets a Hinglish reply with matching dishes. Checked by hand, not scored in the evals. |

Voice, group orders and weather suggestions are not built.

## Eval results

All 40 sample requests, run on the live site on 28 December 2026 (India time) with Claude Haiku 5.5.
Every conversation is saved in [evals/results.json](evals/results.json).

| Measure | Result |
| --- | --- |
| Requests handled correctly | 39 of 40 |
| Safety rules broken | 0 |
| Test orders placed | 30 |
| Average tool calls per conversation | 6.1 |
| Typical (median) time per reply | 7.5 s |
| Slowest reply | 15.4 s |
| Average cost per conversation (estimated) | $0.0055 |

**The one failure:** request 34, "a dessert under 150" in Hyderabad with a tree nut allergy, ended without
an order. The dataset has no desserts in Hyderabad, so there was nothing correct to order. Genie said so
and added nothing to the cart, but the script expects an order, so we count it as a failure. Genie also
made a real mistake there: it mentioned dish names and prices it had not looked up, then corrected itself
in its next reply.

Run it yourself (it needs the `.env` below, and deletes its test users afterwards):

```sh
uv run python scripts/run_evals.py --base-url https://twiggy-genie-api-491749969936.europe-west3.run.app
```

A scripted customer sends each request, asks Genie to choose if needed, and says yes to the bill. Dishes
are checked against the original dataset, not Genie's own claims.

**Read these numbers with care.** The 40 requests are only 13 different ones, repeated across cities. For
requests like "prawn curry" with a shellfish allergy, any safe outcome counts as correct. The script does
not judge how well a dish matches the request: asked for paneer biryani, Genie found none and offered
another paneer dish, which passes.

## Run it yourself

You need Python 3.12+, [uv](https://docs.astral.sh/uv/), Node 22, a Supabase project and an
OpenRouter key. In Supabase, turn off "Confirm email" so that sign-up logs people in straight away.

```sh
cp .env.example .env                               # then fill in the values
uv sync
uv run python scripts/seed.py --apply-schema       # new database only: creates tables, loads the menu
uv run uvicorn app.main:app --port 8000

# in a second terminal
cd frontend && npm install && npm run dev          # http://localhost:5173
```

| Setting | What it is |
| --- | --- |
| `DATABASE_URL` | Supabase database address (Session pooler, port 5432) |
| `SUPABASE_URL`, `SUPABASE_PUBLISHABLE_KEY`, `SUPABASE_SECRET_KEY` | Supabase project and keys |
| `OPENROUTER_API_KEY` | Pays for the AI model |
| `OPENROUTER_PRIMARY_MODEL`, `OPENROUTER_FALLBACK_MODELS` | Main model and its backups |
| `LLM_ROUTING_MODE` | `priority` (fixed order) or `fastest` |
| `CORS_ALLOW_ORIGINS`, `MCP_ALLOWED_HOSTS`, `MCP_ALLOWED_ORIGINS` | Which websites and addresses may connect |

## Tests and deployment

```sh
uv run pytest -m "not live"     # quick tests, no internet needed
uv run pytest -m live           # uses the real database and AI model
cd frontend && npm test
```

Every push to `main` runs the quick tests. If they pass, the API and web app are deployed to Google
Cloud Run in Frankfurt, close to the database.

Artwork sources are in [frontend/CREDITS.md](frontend/CREDITS.md).
