from mcp.server import MCPServer

mcp = MCPServer("MiniMenu")

MENU = {
    "dosa": {"price": 120, "veg": True},
    "biryani": {"price": 260, "veg": False},
}

@mcp.tool()
def list_dishes(veg_only: bool = False) -> list[dict]:
    """Return available dishes, optionally filtered to vegetarian items."""
    return [
        {"name": name, **info}
        for name, info in MENU.items()
        if not veg_only or info["veg"]
    ]

@mcp.tool()
def check_price(dish_name: str, quantity: int = 1) -> dict:
    """Calculate the total price for a dish and quantity."""
    dish = MENU.get(dish_name.lower())
    if not dish:
        return {"error": f"Dish '{dish_name}' not found"}
    return {"dish": dish_name, "quantity": quantity, "total": dish["price"] * quantity}

if __name__ == "__main__":
    # Serves the MCP endpoint over HTTP at http://127.0.0.1:8000/mcp
    mcp.run(transport="streamable-http", host="127.0.0.1", port=8000)
