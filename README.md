# Twiggy Genie

**Live app:** https://twiggy-genie-web-491749969936.europe-west3.run.app

## About

Twiggy Genie lets you order food by saying what you want: "something spicy under ₹300 that arrives
in 30 minutes, no peanuts, I'm vegetarian". Genie searches the restaurants in your city, fills your
tiffin, shows you the bill, and orders only after you say yes.

It has three parts:

- **Commerce API:** restaurants, menus, carts, orders and a simulated delivery, built with FastAPI
  and Postgres.
- **MCP server:** the same ordering tools at `/mcp`, so AI assistants that support MCP can use them.
- **Genie web app:** streaming chat with visible tool steps, a live cart and order tracking, built
  with React.

Safety rules live in code, not only in the prompt. A dish that contains your allergens or breaks your
diet can't be added to the cart. An order needs an unexpired confirmation from its preview, and one
above ₹2,000 needs a second confirmation. Instructions hidden in restaurant descriptions are treated
as data.

The web app is one tiffin stall on one street corner. Sheru the tiger works the day shift and Twiggy
the koala works the night shift, over a wall of vintage Indian matchbox labels and Kalighat
paintings. See [frontend/README.md](frontend/README.md) to run it and
[frontend/CREDITS.md](frontend/CREDITS.md) for artwork sources.
