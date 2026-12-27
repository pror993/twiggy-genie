import {
  QueryClient,
  queryOptions,
  useMutation,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query";
import { useEffect } from "react";
import { api, ApiError } from "./client";
import { streamSse } from "./sse";
import type {
  Cart,
  Menu,
  Order,
  OrderStatusUpdate,
  Profile,
  ProfileInput,
  RestaurantSearch,
} from "./types";

const STREAM_RETRY_MS = 3000;

export const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 30_000,
      // Only connection and server failures can succeed on a retry.
      retry: (count, error) =>
        count < 2 && error instanceof ApiError && (error.status === 0 || error.status >= 500),
    },
  },
});

export const profileQuery = queryOptions({
  queryKey: ["profile"],
  queryFn: () => api<Profile>("/api/profile"),
});

export const cartQuery = queryOptions({
  queryKey: ["cart"],
  queryFn: () => api<Cart>("/api/cart"),
});

export const ordersQuery = queryOptions({
  queryKey: ["orders"],
  queryFn: () => api<Order[]>("/api/orders"),
});

export const orderQuery = (id: string) =>
  queryOptions({ queryKey: ["orders", id], queryFn: () => api<Order>(`/api/orders/${id}`) });

export const restaurantsQuery = (search: string) =>
  queryOptions({
    queryKey: ["restaurants", search],
    queryFn: () => api<RestaurantSearch>(`/api/restaurants?${search}`),
  });

/** Cuisines with at least one dish this user can eat in their city; no city has every cuisine. */
export const cuisinesQuery = queryOptions({
  ...restaurantsQuery("include_closed=true&limit=100"),
  select: ({ restaurants }) => [...new Set(restaurants.map(({ cuisine }) => cuisine))].sort(),
});

export const menuQuery = (id: string) =>
  queryOptions({
    queryKey: ["menu", id],
    queryFn: () => api<Menu>(`/api/restaurants/${encodeURIComponent(id)}/menu`),
  });

export interface CartChange {
  dish_id: string;
  quantity: number;
  mode: "add" | "set";
  replace_cart?: boolean;
}

export function useChangeCart() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (body: CartChange) => api<Cart>("/api/cart/items", { method: "POST", body }),
    onSuccess: (cart) => client.setQueryData(cartQuery.queryKey, cart),
  });
}

export function useSaveProfile() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (body: ProfileInput) => api<Profile>("/api/profile", { method: "PATCH", body }),
    onSuccess: (profile) => {
      // Diet, allergens, city and budget change what every other screen shows.
      client.removeQueries({ predicate: (q) => q.queryKey[0] !== "profile" });
      client.setQueryData(profileQuery.queryKey, profile);
    },
  });
}

export function useCancelOrder(id: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: () => api<Order>(`/api/orders/${id}/cancel`, { method: "POST", body: {} }),
    onSuccess: (order) => {
      client.setQueryData(orderQuery(id).queryKey, order);
      void client.invalidateQueries({ queryKey: ordersQuery.queryKey, exact: true });
    },
  });
}

export const isFinished = (order: Pick<Order, "status">) =>
  order.status === "DELIVERED" || order.status === "CANCELLED";

/** Load an order and keep it current from its status stream until it finishes. */
export function useLiveOrder(id: string) {
  const client = useQueryClient();
  const query = useQuery(orderQuery(id));
  const live = query.data !== undefined && !isFinished(query.data);

  useEffect(() => {
    if (!live) return;
    const abort = new AbortController();
    const { queryKey } = orderQuery(id);

    async function follow() {
      while (!abort.signal.aborted) {
        try {
          for await (const { event, data } of streamSse(`/api/orders/${id}/stream`, {
            signal: abort.signal,
          })) {
            if (event !== "order_status") continue;
            const update = data as OrderStatusUpdate;
            client.setQueryData(
              queryKey,
              (order) =>
                order && {
                  ...order,
                  status: update.status,
                  eta_minutes: update.eta_minutes,
                  events: update.events,
                },
            );
            void client.invalidateQueries({ queryKey: ordersQuery.queryKey, exact: true });
            if (isFinished(update)) return;
          }
        } catch (error) {
          if (error instanceof ApiError && error.status >= 400 && error.status < 500) return;
        }
        await new Promise((resolve) => setTimeout(resolve, STREAM_RETRY_MS));
      }
    }
    void follow();
    return () => abort.abort();
  }, [client, id, live]);

  return query;
}
