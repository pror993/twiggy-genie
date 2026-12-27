/** Mirrors app/schemas/*.py and the SSE payloads in app/api/{chat,orders}.py. */

export const CITIES = ["Bengaluru", "Chennai", "Delhi", "Hyderabad", "Mumbai", "Pune"] as const;
export const ALLERGENS = ["dairy", "egg", "gluten", "peanut", "shellfish", "soy", "tree_nut"] as const;

export type City = (typeof CITIES)[number];
export type Diet = "veg" | "jain" | "eggetarian" | "nonveg";
export type VegType = "veg" | "egg" | "nonveg";
export type OrderStatus =
  | "PLACED"
  | "ACCEPTED"
  | "PREPARING"
  | "OUT_FOR_DELIVERY"
  | "DELIVERED"
  | "CANCELLED";

export interface ProfileInput {
  city: City;
  address: string | null;
  lat: number | null;
  lng: number | null;
  diet: Diet;
  allergens: string[];
  budget: number;
}

export interface Profile extends ProfileInput {
  id: string;
  is_eval: boolean;
}

export interface AuthResponse {
  token: string | null;
  refresh_token: string | null;
  user: Profile;
  email_confirmation_required: boolean;
}

export interface Restaurant {
  id: string;
  name: string;
  city: string;
  cuisine: string;
  description: string;
  rating: number;
  open_time: string;
  close_time: string;
  is_open: boolean;
  price_band: number;
}

export interface RestaurantSummary extends Restaurant {
  eta_minutes: number | null;
  prep_time_minutes: number | null;
  matching_safe_dish_count: number;
  sample_safe_dishes: { dish_id: string; name: string; price_inr: number }[];
}

export interface RestaurantSearch {
  restaurants: RestaurantSummary[];
  total_count: number;
  note: string | null;
}

export interface Dish {
  dish_id: string;
  name: string;
  veg_type: VegType;
  jain_friendly: boolean;
  spice_level: number;
  price_inr: number;
  prep_time_minutes: number;
  rating: number;
  allergens: string[];
  eta_minutes: number | null;
  is_safe_for_user: boolean;
  unsafe_reasons: string[];
}

export interface Menu {
  restaurant: Restaurant;
  dishes: Dish[];
  note: string | null;
}

export interface CartItem {
  dish_id: string;
  name: string;
  veg_type: VegType;
  price_inr: number;
  quantity: number;
  line_total_inr: number;
  is_safe_for_user: boolean;
  unsafe_reasons: string[];
}

export interface Cart {
  restaurant: Restaurant | null;
  items: CartItem[];
  total_inr: number;
  eta_minutes: number | null;
  exceeds_budget: boolean;
  user_budget_inr: number;
  requires_high_value_confirmation: boolean;
  note: string | null;
}

export interface OrderPreview {
  confirmation_id: string;
  expires_at: string;
  fulfillment_type: "delivery" | "takeaway";
  restaurant: Restaurant;
  items: CartItem[];
  total_inr: number;
  prep_time_minutes: number;
  eta_minutes: number | null;
  delivery_address: string | null;
  requires_high_value_confirmation: boolean;
  exceeds_user_budget: boolean;
  user_budget_inr: number;
  note: string | null;
}

export interface OrderEvent {
  status: OrderStatus;
  source: string;
  created_at: string;
}

export interface Order {
  order_id: string;
  status: OrderStatus;
  fulfillment_type: "delivery" | "takeaway";
  restaurant: Restaurant;
  items: { dish_id: string | null; name: string; veg_type: VegType; quantity: number; line_total_inr: number }[];
  total_inr: number;
  eta_minutes: number | null;
  delivery_address: string | null;
  placed_at: string;
  cancel_reason: string | null;
  events: OrderEvent[];
}

export type OrderStatusUpdate = Pick<Order, "order_id" | "status" | "eta_minutes" | "events">;

export interface ChatHistory {
  thread_id: string;
  messages: { role: "user" | "assistant"; content: string }[];
}

interface ToolFailure {
  error_code: string;
  message: string;
}

type ToolResult = { tool: string; summary: string; latency_ms: number } & (
  | { ok: true; data: Record<string, unknown> }
  | { ok: false; data: ToolFailure }
);

export type ChatEvent =
  | { event: "session"; data: { thread_id: string } }
  | { event: "text_delta"; data: { content: string } }
  | { event: "tool_start"; data: { tool: string; args: Record<string, unknown> } }
  | { event: "tool_result"; data: ToolResult }
  | { event: "cart_updated"; data: Cart }
  | { event: "order_placed"; data: Order }
  | { event: "guardrail_triggered"; data: { layer: string; code: string; message: string } }
  | { event: "telemetry"; data: { tool_calls: number; latency_ms: number } }
  | { event: "error"; data: { code: string; message: string } }
  | { event: "done"; data: { status: "ok" | "error" } };
