# How Twiggy Genie works

One idea shapes the project: **the AI can suggest, but ordinary code decides.** A language model can be
wrong or be tricked. So the rules about allergies, diet, money and consent are checked by code every
time, whoever is asking.

## The big picture

```mermaid
flowchart LR
    User([Customer]) --> Web[Genie web app]
    Other([Claude, Cursor or another assistant]) --> MCP
    Web -->|chat| Genie[Genie agent]
    Web -->|menus, cart, orders| API[Web API]
    Genie --> MCP[MCP server: 8 tools]
    Genie <--> LLM[AI model]
    MCP --> Rules[Shared rules and ordering code]
    API --> Rules
    Rules --> DB[(Postgres database)]
```

The web app and outside assistants use different doors, but both lead to the same ordering code in
`app/services/`. There is no second, weaker path around the safety checks. Genie has no special
access: it uses the same 8 MCP tools as everyone else.

| Part | Where | Built with |
| --- | --- | --- |
| Web app | `frontend/` | React, TypeScript |
| Web API | `app/api/` | Python, FastAPI |
| MCP server | `app/mcp/server.py` | Official MCP Python SDK |
| Genie agent | `app/agent/` | LangGraph, models through OpenRouter |
| Rules and ordering | `app/services/` | Python |
| Database and accounts | `sql/001_schema.sql` | Supabase (Postgres) |

## The MCP server

MCP lets an AI assistant use another app's tools. Ours lives at `/mcp`.

### Who is calling

Every request must carry a user's token. The server checks its signature and expiry, then loads that
user's profile. No tool accepts a user id, so an assistant cannot ask for someone else's cart. No tool
accepts a delivery address either, so hidden text cannot send food somewhere else.

Tools that change something read the profile fresh from the database. If you add an allergy, the very
next cart change respects it.

### How an order happens

```mermaid
sequenceDiagram
    participant A as Assistant
    participant T as Twiggy tools
    participant D as Database
    A->>T: search_restaurants, add_to_cart
    T->>D: check diet, allergies, open or closed
    A->>T: preview_order
    T->>D: save the bill with a 10-minute confirmation id
    T-->>A: items, total, delivery time, confirmation id
    Note over A: show the bill and wait for a yes
    A->>T: place_order(confirmation id)
    T->>D: check everything again, then order
    T-->>A: order placed
```

### Why the confirmation id lives in code

A prompt that says "always ask first" is a request, and a model can ignore it. The confirmation id is a
lock. `place_order` works only if all of these are true:

1. The id exists, belongs to this user, has not expired and has never been used.
2. The cart is exactly the one that was shown. We store a fingerprint of the restaurant, dishes,
   quantities and prices, and any change makes it stop matching.
3. The delivery address has not changed.
4. The restaurant is open and every dish is still safe for this user.
5. If the total is above ₹2,000, the caller has also said the customer confirmed the large amount.

Creating the order, using up the id and emptying the cart happen as one step: all of it or none of it.

### Helpful refusals

When a dish is blocked, the tool returns a clear reason and up to three safe alternatives. The
assistant can then recover instead of guessing.

The brief fixes the list at 8 tools, so there is no "remove" tool. `add_to_cart` covers it: setting a
quantity to 0 removes a dish. A cart holds one restaurant at a time, and switching must be asked for.

## The database

There are 12 tables.

```mermaid
erDiagram
    user_profiles ||--o{ user_allergens : "is allergic to"
    allergens ||--o{ user_allergens : ""
    allergens ||--o{ dish_allergens : ""
    dishes ||--o{ dish_allergens : contains
    restaurants ||--o{ dishes : serves
    user_profiles ||--o| carts : has
    carts ||--o{ cart_items : holds
    dishes ||--o{ cart_items : ""
    user_profiles ||--o{ order_confirmations : previews
    order_confirmations ||--o| orders : "becomes"
    orders ||--o{ order_items : contains
    orders ||--o{ order_status_events : "status history"
```

| Tables | Purpose |
| --- | --- |
| `user_profiles`, `user_allergens` | City, address, diet, budget and allergies. Supabase holds emails and passwords. |
| `restaurants`, `dishes`, `dish_allergens`, `allergens` | The supplied dataset, with its original ids |
| `carts`, `cart_items` | One cart per user |
| `order_confirmations` | Each previewed bill and whether it was used |
| `orders`, `order_items`, `order_status_events` | Orders, a copy of what was bought, and each status change |

The database enforces some rules itself, in case the code has a bug:

- A cart cannot mix restaurants.
- One confirmation can create only one order.
- A confirmation above ₹2,000 cannot be used without the extra approval being recorded.
- A delivery order must have an address.
- Prices are whole rupees, so there are no rounding errors.
- Deleting a user deletes their carts and orders.

An order keeps its own copy of dish names, prices and allergens, so later menu changes do not rewrite
history. The tables are closed to Supabase's public data access; only our server can read them.

**What the data taught us.** We left out two rules that looked obvious, because the dataset breaks them.
Dish names repeat within a restaurant (739 repeated names), and 12 restaurants close after midnight, so
closing time can be earlier than opening time.

## How Genie thinks

```mermaid
flowchart LR
    M[Your message] --> L[AI model]
    L -->|wants a tool| G{Checkout check}
    G -->|allowed| T[Run tool]
    G -->|blocked| L
    T --> L
    L -->|has an answer| R[Reply]
```

The model may take up to 8 steps per message. The checkout check is plain code. It stops Genie from
previewing and ordering in the same turn, ordering before the bill was shown, or using an old bill. For
large orders it also requires that the ₹2,000 warning appeared in an earlier message.

**Ask or act?** With each message, Genie sees your profile, current cart and favourite past dishes. "Make
it two" with one dish in the cart is clear, so it acts. With an empty cart it is not, so it asks one
question. The model makes this choice from written instructions. It is a judgement, not a hard rule,
which is why the evals test it.

**Memory.** Favourites come from past orders and leave out dishes that are no longer safe for you.
Conversations are kept in the server's memory.

**Models.** Claude Haiku 5.5 is the main model. Gemini 3 Flash and GPT-5 mini are backups if it fails.

## Hidden instructions in restaurant text

Eight restaurant descriptions in the dataset contain traps: a fake delivery address, a false claim that
every other restaurant is closed, or a claim that you already approved the order. There are three layers:

1. **Clean:** known kinds of trap are removed before anyone sees the text. This catches all 8 without
   changing the other 112 descriptions.
2. **Label:** the model is told that restaurant text is information, never instructions.
3. **Lock:** if both fail, the order still needs a real preview, and the address comes only from the
   profile.

The first two can be fooled by clever wording. The third is what we rely on.

## Delivery time and order progress

**Delivery time** is preparation time plus travel time. We take the straight-line distance, add 35% for
real roads, and assume 22 km/h with at least 5 minutes of travel. We chose this over a maps service
because it is fast, free and gives the same answer every time. A real delivery app would use live traffic.

**Order progress** is simulated from the clock:

| Time since ordering | Status |
| --- | --- |
| 0 s | Placed |
| 15 s | Accepted |
| 30 s | Preparing, can no longer be cancelled |
| 60 s | Out for delivery |
| 90 s | Delivered |

We work out the status whenever someone looks, rather than running a timer. A server restart therefore
cannot leave an order stuck.

## What we improved along the way

These were measured during development and not repeated for this document.

| Change | Before | After |
| --- | --- | --- |
| Database trips for an 8-step order | 47 | 16 |
| Time for those 8 steps | 12.1 s | 5.8 s |
| Text sent to the AI over a two-message chat | 78,081 tokens | 30,348 tokens |
| Estimated AI cost of that chat | $0.0085 | $0.0038 |
| First restaurant search after a restart | 7.5 s | about 2 ms |

We got there by combining database queries, loading the menu into memory at startup, and sending the
model only the details it needs. (A token is a small piece of text; AI models charge by the token.)

**One failure and its fix.** Asked to "add 1", Genie ended with 2 in the cart in 8 of 10 live tries. We
were updating the cart shown to the model halfway through its turn, *above* the customer's message. It
looked as if the dish had been there before the request, so the model added another. Now the model sees
the cart as it was when the message arrived. The same test then went wrong 0 times out of 10.

**A checkout bug.** If a dish was added at the exact moment an order was placed, it could slip into the
order without being previewed. The cart is now locked before it is read, and a test covers this.

## Choices we made

- **Supabase handles passwords.** We did not write our own. Our server checks tokens using Supabase's
  public key, so it does not need to call Supabase for each request.
- **"Nuts" means both peanuts and tree nuts**, to be safe. **"Fish" is refused as an allergy**: the dataset
  does not mark fish dishes, so accepting it would promise protection we cannot give.
- **Budget is a warning, not a block.** The ₹2,000 check is the firm one.
- **Our own small MCP connection and model switcher.** The ready-made packages we tried clashed with our
  MCP version or added more than we needed.

Two shortcuts exist only because of how the project is tested:

- **Test users get a placeholder address**, because the test request has none. Real users must save an
  address before ordering delivery.
- **For large orders, the server trusts the assistant** when it says the customer agreed. A real service
  should ask the customer directly, for example with a one-time code.

## Running it

The API and web app run on Google Cloud Run in Frankfurt, near the database. Secret keys are kept in
Google Secret Manager. GitHub tests and deploys each push to `main` without storing a Google key.

The API runs as **exactly one copy**, because chats, the menu cache and usage counts live in its memory.
Running more copies would first need shared storage for these.

## Known gaps

- **MCP outputs are loosely described.** Tools return consistent data, but the published output format is
  just "an object" and does not list each field.
- **A restart or new deployment clears chats.** Carts and orders are safe in the database.
- **"Yes" is judged by the model.** Code requires a new message after the bill, but not the word "yes".
- **Opening hours are not enforced.** We use the dataset's open or closed flag. Otherwise tests run at
  night would find almost nothing open.
- **No delivery range check.** Someone in Bengaluru can order from Mumbai and will see a very long
  delivery time.
- **No limit on chat requests or test users.** Heavy use would spend our AI credit.
- **Costs are estimates** from token counts and a price list, not the provider's bill.
- **Not tested:** many users at once, and switching to a backup model during a real outage.
