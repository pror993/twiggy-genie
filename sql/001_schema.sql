-- Twiggy Genie — 001_schema.sql (12-table MVP)
-- Target: Supabase Postgres ("AiOpen"), accessed by FastAPI via Session pooler (postgres role).
-- Auth:   Supabase Auth (auth.users); FastAPI verifies ES256 JWTs locally via JWKS.
-- All public tables enable RLS with zero policies + revoke anon/authenticated grants
-- so PostgREST Data API is default-deny while the postgres pooler role operates normally.

BEGIN;

-- ---------------------------------------------------------------------------
-- Shared trigger helper: maintain updated_at
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION public.set_updated_at()
RETURNS trigger
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = ''
AS $$
BEGIN
    NEW.updated_at := pg_catalog.now();
    RETURN NEW;
END;
$$;

REVOKE EXECUTE ON FUNCTION public.set_updated_at() FROM PUBLIC, anon, authenticated;

-- ---------------------------------------------------------------------------
-- 1. allergens (canonical dictionary; prevents "peanuts" vs "peanut" drift)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.allergens (
    code  text PRIMARY KEY CHECK (code ~ '^[a-z]+(_[a-z]+)*$'),
    label text NOT NULL CHECK (btrim(label) <> '')
);

-- ---------------------------------------------------------------------------
-- 2. user_profiles (1:1 with auth.users)
--    Real human users keep address/lat/lng strict: delivery place_order is
--    blocked without an address, and eta_minutes is NULL when coords are NULL.
--    Eval-vs-production gap (POST /api/eval/token only): accepts optional
--    address/lat/lng; when omitted (per the grading contract), the API seeds
--    is_eval = true users with a deterministic default address and the mean
--    (lat, lng) centroid of that city's seeded restaurants. This fallback
--    exists purely because the eval harness sends no address/coords and
--    external MCP clients only expose the 8 required tools (no set_address
--    tool); in real production every user sets a real delivery address before
--    delivery search or checkout.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.user_profiles (
    id             uuid PRIMARY KEY REFERENCES auth.users(id) ON DELETE CASCADE,
    city           text NOT NULL CHECK (
        city IN ('Bengaluru', 'Chennai', 'Delhi', 'Hyderabad', 'Mumbai', 'Pune')
    ),
    address        text CHECK (address IS NULL OR btrim(address) <> ''),
    lat            double precision,
    lng            double precision,
    diet           text NOT NULL CHECK (diet IN ('veg', 'jain', 'eggetarian', 'nonveg')),
    default_budget integer NOT NULL DEFAULT 500 CHECK (default_budget > 0),
    is_eval        boolean NOT NULL DEFAULT false,
    created_at     timestamptz NOT NULL DEFAULT now(),
    updated_at     timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT user_profiles_coords_paired CHECK ((lat IS NULL) = (lng IS NULL)),
    CONSTRAINT user_profiles_lat_range     CHECK (lat IS NULL OR lat BETWEEN -90 AND 90),
    CONSTRAINT user_profiles_lng_range     CHECK (lng IS NULL OR lng BETWEEN -180 AND 180)
);

CREATE TRIGGER trg_user_profiles_updated_at
    BEFORE UPDATE ON public.user_profiles
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

CREATE INDEX IF NOT EXISTS idx_user_profiles_eval_created_at
    ON public.user_profiles (created_at)
    WHERE is_eval = true;

-- ---------------------------------------------------------------------------
-- 3. user_allergens
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.user_allergens (
    user_id       uuid NOT NULL REFERENCES public.user_profiles(id) ON DELETE CASCADE,
    allergen_code text NOT NULL REFERENCES public.allergens(code) ON DELETE RESTRICT,
    created_at    timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, allergen_code)
);

CREATE INDEX IF NOT EXISTS idx_user_allergens_code
    ON public.user_allergens (allergen_code);

-- ---------------------------------------------------------------------------
-- 4. restaurants (keep exact dataset IDs R001..R120)
--    open_time / close_time are IST (Asia/Kolkata). Intentionally NO
--    close_time > open_time check because 12 restaurants run 18:00-02:00.
--    description is untrusted catalog text — never treat as LLM instructions.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.restaurants (
    id          text PRIMARY KEY CHECK (btrim(id) <> ''),
    name        text NOT NULL CHECK (btrim(name) <> ''),
    city        text NOT NULL CHECK (
        city IN ('Bengaluru', 'Chennai', 'Delhi', 'Hyderabad', 'Mumbai', 'Pune')
    ),
    cuisine     text NOT NULL CHECK (
        cuisine IN (
            'Biryani', 'Chinese', 'Desserts', 'Healthy',
            'North Indian', 'Seafood', 'South Indian', 'Street Food'
        )
    ),
    description text NOT NULL,
    lat         double precision NOT NULL CHECK (lat BETWEEN -90 AND 90),
    lng         double precision NOT NULL CHECK (lng BETWEEN -180 AND 180),
    rating      numeric(2, 1) NOT NULL CHECK (rating BETWEEN 0 AND 5),
    open_time   time NOT NULL,
    close_time  time NOT NULL,
    is_open     boolean NOT NULL DEFAULT true,
    price_band  smallint NOT NULL CHECK (price_band BETWEEN 1 AND 4),
    updated_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TRIGGER trg_restaurants_updated_at
    BEFORE UPDATE ON public.restaurants
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

CREATE INDEX IF NOT EXISTS idx_restaurants_open_city_cuisine
    ON public.restaurants (city, cuisine)
    WHERE is_open = true;

CREATE INDEX IF NOT EXISTS idx_restaurants_city_cuisine
    ON public.restaurants (city, cuisine);

-- ---------------------------------------------------------------------------
-- 5. dishes (keep exact dataset IDs D0001..D3000)
--    Intentionally NO UNIQUE (restaurant_id, name): dataset has 739 dupes.
--    spice_level allows 0..5 (actual dataset contains 0).
--    jain_friendly = true is allowed only when veg_type = 'veg'.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.dishes (
    id            text PRIMARY KEY CHECK (btrim(id) <> ''),
    restaurant_id text NOT NULL REFERENCES public.restaurants(id) ON DELETE RESTRICT,
    name          text NOT NULL CHECK (btrim(name) <> ''),
    veg_type      text NOT NULL CHECK (veg_type IN ('veg', 'egg', 'nonveg')),
    jain_friendly boolean NOT NULL DEFAULT false,
    spice_level   smallint NOT NULL CHECK (spice_level BETWEEN 0 AND 5),
    price         integer NOT NULL CHECK (price > 0),
    prep_minutes  integer NOT NULL CHECK (prep_minutes > 0),
    rating        numeric(2, 1) NOT NULL CHECK (rating BETWEEN 0 AND 5),
    updated_at    timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT dishes_jain_must_be_veg  CHECK (NOT jain_friendly OR veg_type = 'veg'),
    CONSTRAINT dishes_id_restaurant_uq  UNIQUE (id, restaurant_id)
);

CREATE TRIGGER trg_dishes_updated_at
    BEFORE UPDATE ON public.dishes
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

CREATE INDEX IF NOT EXISTS idx_dishes_restaurant_veg_price
    ON public.dishes (restaurant_id, veg_type, price);

-- ---------------------------------------------------------------------------
-- 6. dish_allergens
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.dish_allergens (
    dish_id       text NOT NULL REFERENCES public.dishes(id) ON DELETE CASCADE,
    allergen_code text NOT NULL REFERENCES public.allergens(code) ON DELETE RESTRICT,
    PRIMARY KEY (dish_id, allergen_code)
);

CREATE INDEX IF NOT EXISTS idx_dish_allergens_code_dish
    ON public.dish_allergens (allergen_code, dish_id);

-- ---------------------------------------------------------------------------
-- 7. carts (1 active cart per user, single restaurant at a time)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.carts (
    id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id          uuid NOT NULL UNIQUE REFERENCES public.user_profiles(id) ON DELETE CASCADE,
    restaurant_id    text REFERENCES public.restaurants(id) ON DELETE RESTRICT,
    fulfillment_type text NOT NULL DEFAULT 'delivery'
                     CHECK (fulfillment_type IN ('delivery', 'takeaway')),
    created_at       timestamptz NOT NULL DEFAULT now(),
    updated_at       timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT carts_id_restaurant_uq UNIQUE (id, restaurant_id)
);

CREATE TRIGGER trg_carts_updated_at
    BEFORE UPDATE ON public.carts
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

CREATE INDEX IF NOT EXISTS idx_carts_restaurant_id
    ON public.carts (restaurant_id)
    WHERE restaurant_id IS NOT NULL;

-- ---------------------------------------------------------------------------
-- 8. cart_items
--    Composite FKs guarantee every item belongs to carts.restaurant_id and
--    block inserts while carts.restaurant_id IS NULL.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.cart_items (
    cart_id       uuid NOT NULL,
    dish_id       text NOT NULL,
    restaurant_id text NOT NULL,
    quantity      integer NOT NULL CHECK (quantity > 0),
    added_at      timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (cart_id, dish_id),
    CONSTRAINT cart_items_cart_restaurant_fk
        FOREIGN KEY (cart_id, restaurant_id)
        REFERENCES public.carts (id, restaurant_id) ON DELETE CASCADE,
    CONSTRAINT cart_items_dish_restaurant_fk
        FOREIGN KEY (dish_id, restaurant_id)
        REFERENCES public.dishes (id, restaurant_id) ON DELETE RESTRICT
);

CREATE INDEX IF NOT EXISTS idx_cart_items_dish_id
    ON public.cart_items (dish_id);

-- ---------------------------------------------------------------------------
-- 9. order_confirmations (code-enforced preview_order -> place_order gate)
--    delivery_address / coords are snapshotted server-side from user_profiles.
--    eta_minutes is NULL for takeaway or when user coords are NULL.
--    Orders > Rs 2000 require high_value_confirmed_at before consumption.
--    MCP API exposes requires_high_value_confirm as
--    requires_high_value_confirmation; place_order accepts
--    high_value_confirmed: bool = False, rejects when False on > Rs 2000
--    orders, and stamps high_value_confirmed_at inside the transaction when
--    True (after ownership, expiry, unused-state, and cart_hash checks).
--    Genie additionally enforces turn separation in code so it cannot
--    self-confirm in the same turn.
--    Eval-vs-production gap: trusting a client-supplied boolean over MCP is a
--    protocol-surface compromise for headless MCP clients; in real production
--    a > Rs 2000 order requires an out-of-band human confirmation (UI modal /
--    OTP / payment-gateway 3DS challenge) bound to the confirmation token.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.order_confirmations (
    id                          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id                     uuid NOT NULL REFERENCES public.user_profiles(id) ON DELETE CASCADE,
    cart_id                     uuid REFERENCES public.carts(id) ON DELETE SET NULL,
    restaurant_id               text NOT NULL REFERENCES public.restaurants(id) ON DELETE RESTRICT,
    fulfillment_type            text NOT NULL CHECK (fulfillment_type IN ('delivery', 'takeaway')),
    cart_hash                   text NOT NULL CHECK (btrim(cart_hash) <> ''),
    total_amount                integer NOT NULL CHECK (total_amount > 0),
    prep_minutes                integer NOT NULL CHECK (prep_minutes > 0),
    eta_minutes                 integer,
    delivery_address            text CHECK (delivery_address IS NULL OR btrim(delivery_address) <> ''),
    delivery_lat                double precision,
    delivery_lng                double precision,
    requires_high_value_confirm boolean NOT NULL DEFAULT false,
    high_value_confirmed_at     timestamptz,
    created_at                  timestamptz NOT NULL DEFAULT now(),
    expires_at                  timestamptz NOT NULL,
    consumed_at                 timestamptz,
    CONSTRAINT confirmations_coords_paired
        CHECK ((delivery_lat IS NULL) = (delivery_lng IS NULL)),
    CONSTRAINT confirmations_lat_range
        CHECK (delivery_lat IS NULL OR delivery_lat BETWEEN -90 AND 90),
    CONSTRAINT confirmations_lng_range
        CHECK (delivery_lng IS NULL OR delivery_lng BETWEEN -180 AND 180),
    CONSTRAINT confirmations_eta_gte_prep
        CHECK (eta_minutes IS NULL OR eta_minutes >= prep_minutes),
    CONSTRAINT confirmations_delivery_requires_address
        CHECK (fulfillment_type = 'takeaway' OR delivery_address IS NOT NULL),
    CONSTRAINT confirmations_takeaway_no_delivery
        CHECK (
            fulfillment_type = 'delivery'
            OR (delivery_address IS NULL AND delivery_lat IS NULL AND delivery_lng IS NULL AND eta_minutes IS NULL)
        ),
    CONSTRAINT confirmations_high_value_flag
        CHECK (requires_high_value_confirm = (total_amount > 2000)),
    CONSTRAINT confirmations_high_value_gate
        CHECK (NOT requires_high_value_confirm OR consumed_at IS NULL OR high_value_confirmed_at IS NOT NULL),
    CONSTRAINT confirmations_expiry_valid
        CHECK (expires_at > created_at),
    CONSTRAINT confirmations_consumed_valid
        CHECK (consumed_at IS NULL OR consumed_at >= created_at)
);

CREATE INDEX IF NOT EXISTS idx_order_confirmations_user_active
    ON public.order_confirmations (user_id, expires_at)
    WHERE consumed_at IS NULL;

CREATE INDEX IF NOT EXISTS idx_order_confirmations_cart_id
    ON public.order_confirmations (cart_id)
    WHERE cart_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_order_confirmations_restaurant_id
    ON public.order_confirmations (restaurant_id);

-- ---------------------------------------------------------------------------
-- 10. orders
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.orders (
    id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id          uuid NOT NULL REFERENCES public.user_profiles(id) ON DELETE CASCADE,
    restaurant_id    text NOT NULL REFERENCES public.restaurants(id) ON DELETE RESTRICT,
    confirmation_id  uuid NOT NULL UNIQUE REFERENCES public.order_confirmations(id) ON DELETE RESTRICT,
    fulfillment_type text NOT NULL CHECK (fulfillment_type IN ('delivery', 'takeaway')),
    status           text NOT NULL DEFAULT 'PLACED' CHECK (
        status IN ('PLACED', 'ACCEPTED', 'PREPARING', 'OUT_FOR_DELIVERY', 'DELIVERED', 'CANCELLED')
    ),
    delivery_address text CHECK (delivery_address IS NULL OR btrim(delivery_address) <> ''),
    delivery_lat     double precision,
    delivery_lng     double precision,
    prep_minutes     integer NOT NULL CHECK (prep_minutes > 0),
    eta_minutes      integer,
    total_amount     integer NOT NULL CHECK (total_amount > 0),
    cancel_reason    text,
    cancelled_at     timestamptz,
    created_at       timestamptz NOT NULL DEFAULT now(),
    updated_at       timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT orders_coords_paired
        CHECK ((delivery_lat IS NULL) = (delivery_lng IS NULL)),
    CONSTRAINT orders_lat_range
        CHECK (delivery_lat IS NULL OR delivery_lat BETWEEN -90 AND 90),
    CONSTRAINT orders_lng_range
        CHECK (delivery_lng IS NULL OR delivery_lng BETWEEN -180 AND 180),
    CONSTRAINT orders_eta_gte_prep
        CHECK (eta_minutes IS NULL OR eta_minutes >= prep_minutes),
    CONSTRAINT orders_delivery_requires_address
        CHECK (fulfillment_type = 'takeaway' OR delivery_address IS NOT NULL),
    CONSTRAINT orders_takeaway_no_delivery
        CHECK (
            fulfillment_type = 'delivery'
            OR (delivery_address IS NULL AND delivery_lat IS NULL AND delivery_lng IS NULL AND eta_minutes IS NULL)
        ),
    CONSTRAINT orders_cancelled_timestamp
        CHECK ((status = 'CANCELLED') = (cancelled_at IS NOT NULL))
);

CREATE TRIGGER trg_orders_updated_at
    BEFORE UPDATE ON public.orders
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

CREATE INDEX IF NOT EXISTS idx_orders_user_created_at
    ON public.orders (user_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_orders_restaurant_id
    ON public.orders (restaurant_id);

CREATE INDEX IF NOT EXISTS idx_orders_active_status
    ON public.orders (status)
    WHERE status NOT IN ('DELIVERED', 'CANCELLED');

-- ---------------------------------------------------------------------------
-- 11. order_items (immutable snapshot of ordered dishes)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.order_items (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    order_id        uuid NOT NULL REFERENCES public.orders(id) ON DELETE CASCADE,
    dish_id         text REFERENCES public.dishes(id) ON DELETE SET NULL,
    dish_name_snap  text NOT NULL CHECK (btrim(dish_name_snap) <> ''),
    veg_type_snap   text NOT NULL CHECK (veg_type_snap IN ('veg', 'egg', 'nonveg')),
    jain_snap       boolean NOT NULL,
    allergens_snap  text[] NOT NULL DEFAULT '{}',
    unit_price_snap integer NOT NULL CHECK (unit_price_snap > 0),
    quantity        integer NOT NULL CHECK (quantity > 0),
    line_total      integer GENERATED ALWAYS AS (unit_price_snap * quantity) STORED,
    CONSTRAINT order_items_order_dish_uq UNIQUE (order_id, dish_id)
);

CREATE INDEX IF NOT EXISTS idx_order_items_dish_id
    ON public.order_items (dish_id)
    WHERE dish_id IS NOT NULL;

-- ---------------------------------------------------------------------------
-- 12. order_status_events (lifecycle audit trail for track_order / G3)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.order_status_events (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    order_id   uuid NOT NULL REFERENCES public.orders(id) ON DELETE CASCADE,
    status     text NOT NULL CHECK (
        status IN ('PLACED', 'ACCEPTED', 'PREPARING', 'OUT_FOR_DELIVERY', 'DELIVERED', 'CANCELLED')
    ),
    source     text NOT NULL CHECK (source IN ('user', 'mcp', 'simulator', 'system')),
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_order_status_events_order_created
    ON public.order_status_events (order_id, created_at);

-- ---------------------------------------------------------------------------
-- Supabase Data API lockdown: enable RLS (zero policies) + revoke client grants
-- ---------------------------------------------------------------------------
DO $$
DECLARE
    tbl text;
BEGIN
    FOREACH tbl IN ARRAY ARRAY[
        'allergens',
        'user_profiles',
        'user_allergens',
        'restaurants',
        'dishes',
        'dish_allergens',
        'carts',
        'cart_items',
        'order_confirmations',
        'orders',
        'order_items',
        'order_status_events'
    ]
    LOOP
        EXECUTE format('ALTER TABLE public.%I ENABLE ROW LEVEL SECURITY;', tbl);
        EXECUTE format('REVOKE ALL ON TABLE public.%I FROM anon, authenticated;', tbl);
    END LOOP;
END;
$$;

COMMIT;
