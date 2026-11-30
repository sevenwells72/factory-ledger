--
-- PostgreSQL database dump
--

\restrict k3kynlX1Al32KqME7duiMGuj41NDGOf3cfDPeRQT5lD94TybfeeaV8pTHX7TZvC

-- Dumped from database version 17.6
-- Dumped by pg_dump version 17.10 (Homebrew)

SET statement_timeout = 0;
SET lock_timeout = 0;
SET idle_in_transaction_session_timeout = 0;
SET transaction_timeout = 0;
SET client_encoding = 'UTF8';
SET standard_conforming_strings = on;
SELECT pg_catalog.set_config('search_path', '', false);
SET check_function_bodies = false;
SET xmloption = content;
SET client_min_messages = warning;
SET row_security = off;

--
-- Name: public; Type: SCHEMA; Schema: -; Owner: -
--

CREATE SCHEMA IF NOT EXISTS public;


--
-- Name: inventory_entry_source; Type: TYPE; Schema: public; Owner: -
--

CREATE TYPE public.inventory_entry_source AS ENUM (
    'received',
    'found_inventory',
    'transfer_in',
    'opening_balance',
    'production_output',
    'adjustment',
    'return'
);


--
-- Name: product_verification_status; Type: TYPE; Schema: public; Owner: -
--

CREATE TYPE public.product_verification_status AS ENUM (
    'verified',
    'incomplete',
    'unverified'
);


--
-- Name: production_context; Type: TYPE; Schema: public; Owner: -
--

CREATE TYPE public.production_context AS ENUM (
    'standard',
    'test_batch',
    'sample',
    'private_label',
    'one_off'
);


--
-- Name: a5_lot_supplier_immutable(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.a5_lot_supplier_immutable() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
BEGIN
    IF NEW.supplier_id IS DISTINCT FROM OLD.supplier_id THEN
        RAISE EXCEPTION 'Lot supplier identity is set at insert; use a new lot' USING ERRCODE='23000';
    END IF;
    RETURN NEW;
END $$;


--
-- Name: generate_order_number(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.generate_order_number() RETURNS trigger
    LANGUAGE plpgsql
    AS $_$
DECLARE
    plant_day date := (now() AT TIME ZONE 'America/New_York')::date;
    today_prefix text := 'SO-' || to_char(plant_day, 'YYMMDD');
    allocated bigint;
BEGIN
    INSERT INTO public.sales_order_number_counters(order_day, last_number)
    SELECT plant_day, COALESCE(MAX(split_part(order_number, '-', 3)::bigint), 0) + 1
    FROM public.sales_orders WHERE order_number ~ ('^' || today_prefix || '-[0-9]+$')
    ON CONFLICT (order_day) DO UPDATE
        SET last_number = GREATEST(sales_order_number_counters.last_number + 1, EXCLUDED.last_number)
    RETURNING last_number INTO allocated;
    NEW.order_number := today_prefix || '-' || lpad(allocated::text, GREATEST(3, length(allocated::text)), '0');
    RETURN NEW;
END $_$;


--
-- Name: ledger_block_append_only_change(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.ledger_block_append_only_change() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
BEGIN
    RAISE EXCEPTION '% is append-only; create a correction event instead', TG_TABLE_NAME
        USING ERRCODE = '23000';
END;
$$;


--
-- Name: ledger_enforce_created_at(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.ledger_enforce_created_at() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
BEGIN
    IF TG_OP = 'INSERT' THEN
        -- Entry time remains database-owned. Only the known provenance
        -- markers are caller-selectable, each on its own tables:
        -- 'api_backfill' for transaction backfills (046) and
        -- 'trace_backfill_048' for the trace-layer backfill (048).
        NEW.created_at := clock_timestamp();
        IF NOT (
            (TG_TABLE_NAME = 'transactions'
                AND NEW.created_at_source IS NOT DISTINCT FROM 'api_backfill')
            OR (TG_TABLE_NAME IN ('trace_events', 'trace_event_lots')
                AND NEW.created_at_source IS NOT DISTINCT FROM 'trace_backfill_048')
        ) THEN
            NEW.created_at_source := 'database';
        END IF;
        IF TG_TABLE_NAME = 'transactions' THEN
            NEW.entry_backfilled := NEW.created_at_source = 'api_backfill';
        END IF;
        IF TG_TABLE_NAME = 'trace_events'
           AND NEW.created_at_source IS DISTINCT FROM 'trace_backfill_048' THEN
            -- recorded_at is DB-owned (§3.2); only the marked backfill may
            -- supply the historical entry time it reconstructs.
            NEW.recorded_at := clock_timestamp();
        END IF;
        RETURN NEW;
    END IF;

    IF NEW.created_at IS DISTINCT FROM OLD.created_at
       OR NEW.created_at_source IS DISTINCT FROM OLD.created_at_source THEN
        RAISE EXCEPTION 'created_at and created_at_source are immutable on %', TG_TABLE_NAME
            USING ERRCODE = '23000';
    END IF;
    RETURN NEW;
END;
$$;


--
-- Name: ledger_fill_transaction_business_time(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.ledger_fill_transaction_business_time() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
BEGIN
    -- Preserve an event time supplied by the inventory write endpoint. The
    -- legacy timestamp-derived value remains the exact fallback for callers
    -- that omit occurred_at.
    IF NEW.occurred_at IS NULL THEN
        NEW.occurred_at := COALESCE(
            NEW."timestamp" AT TIME ZONE 'UTC',
            clock_timestamp()
        );
    END IF;
    IF NEW.business_date IS NULL THEN
        NEW.business_date := timezone('America/New_York', NEW.occurred_at)::date;
    END IF;
    IF NEW.operator_id IS NULL OR btrim(NEW.operator_id) = '' THEN
        NEW.operator_id := COALESCE(
            NULLIF(current_setting('app.operator_id', true), ''),
            'legacy-shared-key'
        );
    END IF;
    RETURN NEW;
END;
$$;


--
-- Name: ledger_force_new_created_at(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.ledger_force_new_created_at() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
BEGIN
    NEW.created_at := clock_timestamp();
    NEW.created_at_source := 'database';
    NEW.operator_id := COALESCE(NULLIF(current_setting('app.operator_id', true), ''), NEW.operator_id, 'legacy-shared-key');
    RETURN NEW;
END;
$$;


--
-- Name: lot_kosher_tier_guard(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.lot_kosher_tier_guard() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
BEGIN
    IF TG_OP='INSERT' THEN
        SELECT kosher_tier INTO NEW.kosher_tier FROM products WHERE id=NEW.product_id;
    ELSIF NEW.kosher_tier IS DISTINCT FROM OLD.kosher_tier THEN
        RAISE EXCEPTION 'LOT_KOSHER_TIER_IMMUTABLE';
    END IF;
    IF TG_OP='UPDATE' AND OLD.kosher_attested_by_actor_id IS NOT NULL
       AND (NEW.kosher_attested_by_actor_id IS DISTINCT FROM OLD.kosher_attested_by_actor_id
            OR NEW.kosher_attested_at IS DISTINCT FROM OLD.kosher_attested_at) THEN
        RAISE EXCEPTION 'LOT_KOSHER_ATTESTATION_IMMUTABLE';
    END IF;
    RETURN NEW;
END $$;


--
-- Name: protect_attachment_provenance(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.protect_attachment_provenance() RETURNS trigger
    LANGUAGE plpgsql
    AS $$ BEGIN
 IF ROW(NEW.attachment_ref,NEW.kind,NEW.storage_path,NEW.sha256,NEW.content_type,NEW.bytes,NEW.uploaded_by_actor_id,NEW.created_at)
 IS DISTINCT FROM ROW(OLD.attachment_ref,OLD.kind,OLD.storage_path,OLD.sha256,OLD.content_type,OLD.bytes,OLD.uploaded_by_actor_id,OLD.created_at)
 OR (OLD.ticket_id IS NOT NULL AND NEW.ticket_id IS DISTINCT FROM OLD.ticket_id)
 OR (OLD.shipment_id IS NOT NULL AND NEW.shipment_id IS DISTINCT FROM OLD.shipment_id)
 OR (OLD.exception_id IS NOT NULL AND NEW.exception_id IS DISTINCT FROM OLD.exception_id) THEN
  RAISE EXCEPTION 'attachment provenance is immutable';
 END IF;
 RETURN NEW;
END $$;


--
-- Name: quick_create_and_add_found_inventory(character varying, character varying, numeric, character varying, character varying, character varying, character varying, character varying, character varying, text, character varying); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.quick_create_and_add_found_inventory(p_product_name character varying, p_product_type character varying, p_quantity numeric, p_reason_code character varying, p_uom character varying DEFAULT 'lb'::character varying, p_storage_type character varying DEFAULT 'ambient'::character varying, p_found_location character varying DEFAULT NULL::character varying, p_estimated_age character varying DEFAULT 'unknown'::character varying, p_suspected_supplier character varying DEFAULT NULL::character varying, p_notes text DEFAULT NULL::text, p_performed_by character varying DEFAULT 'system'::character varying) RETURNS json
    LANGUAGE plpgsql
    AS $$
DECLARE
    v_product_id INTEGER;
    v_lot_result JSON;
BEGIN
    -- Create the product
    INSERT INTO products (
        name,
        type,
        uom,
        storage_type,
        verification_status,
        verification_notes,
        created_via
    ) VALUES (
        p_product_name,
        p_product_type,
        p_uom,
        p_storage_type,
        'unverified',
        'Quick-created during inventory count. ' || COALESCE(p_notes, ''),
        'quick_create_found_inventory'
    ) RETURNING id INTO v_product_id;
    
    -- Create audit record
    INSERT INTO product_verification_history (
        product_id,
        from_status, to_status,
        action, action_notes,
        performed_by
    ) VALUES (
        v_product_id,
        NULL, 'unverified',
        'created',
        'Quick-created during inventory count at ' || COALESCE(p_found_location, 'unknown location'),
        p_performed_by
    );
    
    -- Add found inventory
    SELECT add_found_inventory(
        v_product_id,
        p_quantity,
        p_uom,
        p_reason_code,
        p_found_location,
        p_estimated_age,
        p_suspected_supplier,
        NULL,
        p_notes,
        p_performed_by
    ) INTO v_lot_result;
    
    RETURN json_build_object(
        'success', true,
        'product_id', v_product_id,
        'product_name', p_product_name,
        'verification_status', 'unverified',
        'lot_id', v_lot_result->>'lot_id',
        'lot_code', v_lot_result->>'lot_code',
        'quantity', p_quantity
    );
END;
$$;


--
-- Name: supplier_name_norm(text); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.supplier_name_norm(text) RETURNS text
    LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE
    AS $_$
    SELECT lower(
        regexp_replace(
            replace(replace(btrim($1), '’', ''''), '`', ''''),
            '\s+', ' ', 'g'
        )
    )
$_$;


--
-- Name: update_sales_order_timestamp(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.update_sales_order_timestamp() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
BEGIN
    NEW.updated_at := now();
    RETURN NEW;
END;
$$;


--
-- Name: write_ticket_preserve_committed(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.write_ticket_preserve_committed() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
BEGIN
    IF OLD.status = 'committed' THEN
        RAISE EXCEPTION 'Committed write tickets are immutable' USING ERRCODE = '23000';
    END IF;
    IF TG_OP = 'DELETE' THEN RETURN OLD; END IF;
    RETURN NEW;
END;
$$;


SET default_tablespace = '';

SET default_table_access_method = heap;

--
-- Name: _backup_20260305_batch_formulas; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public._backup_20260305_batch_formulas (
    id integer,
    product_id integer,
    ingredient_product_id integer,
    quantity_lb numeric,
    exclude_from_inventory boolean
);


--
-- Name: _backup_20260305_ingredient_lot_consumption; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public._backup_20260305_ingredient_lot_consumption (
    id integer,
    transaction_id integer,
    ingredient_product_id integer,
    ingredient_lot_id integer,
    quantity_lb numeric(12,2),
    created_at timestamp without time zone
);


--
-- Name: _backup_20260305_lots; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public._backup_20260305_lots (
    id integer,
    product_id integer,
    lot_code text,
    created_at timestamp without time zone,
    entry_source character varying(30),
    entry_source_notes text,
    estimated_age character varying(50),
    found_location character varying(200),
    entry_source_notes_es text,
    status text,
    merged_into_lot_id integer,
    merged_at timestamp with time zone,
    merge_reason text,
    supplier_lot_code text,
    lot_type text,
    received_at timestamp with time zone
);


--
-- Name: _backup_20260305_products; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public._backup_20260305_products (
    id integer,
    name text,
    type text,
    default_batch_lb integer,
    active boolean,
    odoo_code text,
    uom text,
    yield_25lb_cases integer,
    yield_10lb_cases integer,
    yield_retail_cases integer,
    yield_retail_bags integer,
    retail_bag_oz numeric(5,2),
    bags_per_case integer,
    brand text,
    verification_status character varying(20),
    verification_notes text,
    created_via character varying(50),
    verified_by character varying(100),
    verified_at timestamp with time zone,
    production_context character varying(20),
    customer_id uuid,
    customer_name character varying(200),
    has_bom boolean,
    bom_status character varying(50),
    product_category character varying(100),
    pack_size_lbs numeric(10,2),
    units_per_case integer,
    shelf_life_days integer,
    storage_type character varying(50),
    default_case_weight_lb numeric,
    verification_notes_es text,
    label_type text,
    yield_multiplier double precision,
    case_size_lb numeric(10,2)
);


--
-- Name: _backup_20260305_sales_order_lines; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public._backup_20260305_sales_order_lines (
    id integer,
    sales_order_id integer,
    product_id integer,
    quantity_lb numeric(12,2),
    quantity_shipped_lb numeric(12,2),
    unit_price numeric(10,4),
    line_status text,
    notes text,
    created_at timestamp with time zone,
    notes_es text
);


--
-- Name: _backup_20260305_shipment_lines; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public._backup_20260305_shipment_lines (
    id integer,
    shipment_id integer,
    transaction_id integer,
    sales_order_line_id integer,
    product_id integer,
    quantity_lb numeric
);


--
-- Name: _backup_20260305_shipments; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public._backup_20260305_shipments (
    id integer,
    sales_order_id integer,
    customer_id integer,
    shipped_at timestamp with time zone
);


--
-- Name: _backup_20260305_transaction_lines; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public._backup_20260305_transaction_lines (
    id integer,
    transaction_id integer,
    product_id integer,
    lot_id integer,
    quantity_lb numeric
);


--
-- Name: _backup_20260305_transactions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public._backup_20260305_transactions (
    id integer,
    type text,
    "timestamp" timestamp without time zone,
    notes text,
    bol_reference text,
    shipper_name text,
    shipper_code text,
    cases_received integer,
    case_size_lb numeric(10,2),
    customer_name text,
    order_reference text,
    adjust_reason text,
    adjust_reason_es text
);


--
-- Name: actor_write_audit; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.actor_write_audit (
    id bigint NOT NULL,
    actor_id integer NOT NULL,
    operator_id text NOT NULL,
    method text NOT NULL,
    route text NOT NULL,
    target_table text NOT NULL,
    target_id bigint NOT NULL,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    trusted_browser_id bigint,
    CONSTRAINT actor_write_audit_method_check CHECK (((method = ANY (ARRAY['POST'::text, 'PATCH'::text])) OR (method = ANY (ARRAY['PUT'::text, 'DELETE'::text])))),
    CONSTRAINT actor_write_audit_operator_id_check CHECK ((btrim(operator_id) <> ''::text)),
    CONSTRAINT actor_write_audit_target_table_check CHECK (((target_table = ANY (ARRAY['customers'::text, 'lots'::text, 'sales_orders'::text, 'sales_order_lines'::text])) OR (target_table = 'exceptions'::text) OR (target_table = 'notes'::text)))
);


--
-- Name: actor_write_audit_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.actor_write_audit ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.actor_write_audit_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: actors; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.actors (
    id integer NOT NULL,
    name text NOT NULL,
    role text NOT NULL,
    key_hash text NOT NULL,
    active boolean DEFAULT true NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    last_used_at timestamp with time zone,
    CONSTRAINT actors_role_check CHECK ((role = ANY (ARRAY['owner'::text, 'floor'::text, 'office'::text])))
);


--
-- Name: actors_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.actors_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: actors_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.actors_id_seq OWNED BY public.actors.id;


--
-- Name: adjustment_alerts; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.adjustment_alerts (
    id bigint NOT NULL,
    transaction_id integer NOT NULL,
    action text NOT NULL,
    lb numeric(14,4) NOT NULL,
    queued_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    idempotency_key text DEFAULT ('fl-adjustment-alert/'::text || (gen_random_uuid())::text) NOT NULL,
    message jsonb,
    status text DEFAULT 'pending'::text NOT NULL,
    attempts integer DEFAULT 0 NOT NULL,
    last_attempt_at timestamp with time zone,
    last_error text,
    unconfirmed_since timestamp with time zone,
    sent_at timestamp with time zone,
    email_to text,
    provider_id text,
    CONSTRAINT adjustment_alerts_action_check CHECK ((action = ANY (ARRAY['adjust'::text, 'found'::text]))),
    CONSTRAINT adjustment_alerts_attempts_check CHECK ((attempts >= 0)),
    CONSTRAINT adjustment_alerts_key_fits_resend CHECK (((char_length(idempotency_key) >= 1) AND (char_length(idempotency_key) <= 256))),
    CONSTRAINT adjustment_alerts_sent_needs_time CHECK (((status = 'sent'::text) = (sent_at IS NOT NULL))),
    CONSTRAINT adjustment_alerts_status_check CHECK ((status = ANY (ARRAY['pending'::text, 'sent'::text, 'unconfirmed'::text])))
);


--
-- Name: adjustment_alerts_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.adjustment_alerts ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.adjustment_alerts_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: adjustment_reason_codes; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.adjustment_reason_codes (
    code character varying(50) NOT NULL,
    description text NOT NULL,
    requires_location boolean DEFAULT false,
    adjustment_type character varying(50) NOT NULL,
    active boolean DEFAULT true
);


--
-- Name: allergens; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.allergens (
    id integer NOT NULL,
    name text NOT NULL,
    display_order integer
);


--
-- Name: allergens_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.allergens_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: allergens_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.allergens_id_seq OWNED BY public.allergens.id;


--
-- Name: assistant_attachment_links; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.assistant_attachment_links (
    session_id uuid NOT NULL,
    attachment_id bigint NOT NULL,
    actor_id integer NOT NULL,
    filename text NOT NULL,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL
);


--
-- Name: assistant_drafts; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.assistant_drafts (
    id uuid NOT NULL,
    session_id uuid NOT NULL,
    actor_id integer NOT NULL,
    ticket text NOT NULL,
    payload_hash text NOT NULL,
    card jsonb NOT NULL,
    prepare_body jsonb DEFAULT '{}'::jsonb NOT NULL,
    status text DEFAULT 'pending'::text NOT NULL,
    result jsonb,
    record_started_at timestamp with time zone,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    CONSTRAINT assistant_drafts_status_check CHECK ((status = ANY (ARRAY['pending'::text, 'cancelled'::text, 'committed'::text])))
);


--
-- Name: assistant_sessions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.assistant_sessions (
    id uuid NOT NULL,
    actor_id integer NOT NULL,
    state jsonb DEFAULT '{"history": [], "resolved": {}}'::jsonb NOT NULL,
    lease_id uuid,
    lease_until timestamp with time zone,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    updated_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL
);


--
-- Name: assistant_turns; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.assistant_turns (
    session_id uuid NOT NULL,
    id uuid NOT NULL,
    request_hash text NOT NULL,
    response jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL
);


--
-- Name: assistant_unmatched_words; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.assistant_unmatched_words (
    id bigint NOT NULL,
    session_id uuid NOT NULL,
    actor_id integer NOT NULL,
    kind text NOT NULL,
    query text NOT NULL,
    context jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    CONSTRAINT assistant_unmatched_words_query_check CHECK ((length(query) <= 500))
);


--
-- Name: assistant_unmatched_words_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.assistant_unmatched_words ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.assistant_unmatched_words_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: attachments; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.attachments (
    id bigint NOT NULL,
    attachment_ref text NOT NULL,
    kind text NOT NULL,
    storage_path text NOT NULL,
    sha256 text NOT NULL,
    content_type text NOT NULL,
    bytes integer NOT NULL,
    uploaded_by_actor_id integer NOT NULL,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    ticket_id bigint,
    transaction_id integer,
    shipment_id integer,
    exception_id bigint,
    extracted jsonb DEFAULT '{}'::jsonb NOT NULL,
    CONSTRAINT attachments_bytes_check CHECK (((bytes > 0) AND (bytes <= 15728640))),
    CONSTRAINT attachments_content_type_check CHECK ((content_type = ANY (ARRAY['image/jpeg'::text, 'image/png'::text, 'image/webp'::text, 'application/pdf'::text]))),
    CONSTRAINT attachments_kind_check CHECK ((kind = ANY (ARRAY['bol'::text, 'truck_photo'::text, 'correction_photo'::text, 'lot_tag'::text, 'count_sheet'::text, 'signed_packing_slip'::text, 'other'::text]))),
    CONSTRAINT attachments_sha256_check CHECK ((sha256 ~ '^[0-9a-f]{64}$'::text))
);


--
-- Name: attachments_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.attachments ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.attachments_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: batch_formulas; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.batch_formulas (
    id integer NOT NULL,
    product_id integer NOT NULL,
    ingredient_product_id integer NOT NULL,
    quantity_lb numeric(14,4) NOT NULL,
    exclude_from_inventory boolean DEFAULT false
);


--
-- Name: batch_formulas_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.batch_formulas_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: batch_formulas_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.batch_formulas_id_seq OWNED BY public.batch_formulas.id;


--
-- Name: bom_lines; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.bom_lines (
    id integer NOT NULL,
    bom_id integer NOT NULL,
    ingredient_product_id integer NOT NULL,
    quantity_per_batch numeric(12,2),
    percentage numeric(5,2),
    uom character varying(20) DEFAULT 'lb'::character varying,
    sort_order integer DEFAULT 0
);


--
-- Name: bom_lines_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.bom_lines_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: bom_lines_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.bom_lines_id_seq OWNED BY public.bom_lines.id;


--
-- Name: boms; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.boms (
    id integer NOT NULL,
    product_id integer NOT NULL,
    version integer DEFAULT 1,
    status character varying(20) DEFAULT 'draft'::character varying,
    expected_yield_pct numeric(5,2),
    notes text,
    created_by character varying(100),
    created_from_batch_id integer,
    created_at timestamp with time zone DEFAULT now(),
    updated_at timestamp with time zone DEFAULT now()
);


--
-- Name: boms_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.boms_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: boms_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.boms_id_seq OWNED BY public.boms.id;


--
-- Name: certifications; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.certifications (
    id uuid DEFAULT gen_random_uuid() NOT NULL,
    business_date date NOT NULL,
    certified_at timestamp with time zone NOT NULL,
    operator_id text DEFAULT 'legacy-shared-key'::text NOT NULL,
    source_type text DEFAULT 'manual'::text NOT NULL,
    source_message_id text,
    notes text,
    supersedes_certification_id uuid,
    correction_reason text,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    created_at_source text DEFAULT 'database'::text NOT NULL,
    CONSTRAINT certification_correction_reason CHECK ((((supersedes_certification_id IS NULL) AND (correction_reason IS NULL)) OR ((supersedes_certification_id IS NOT NULL) AND (btrim(correction_reason) <> ''::text)))),
    CONSTRAINT certifications_source_type_check CHECK ((source_type = ANY (ARRAY['manual'::text, 'whatsapp_export'::text])))
);


--
-- Name: correction_reason_legacy_codes; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.correction_reason_legacy_codes (
    source text NOT NULL,
    legacy_code text NOT NULL,
    reason_code text NOT NULL,
    note_prefill text,
    CONSTRAINT correction_reason_legacy_codes_legacy_code_check CHECK (((legacy_code <> ''::text) AND (legacy_code = lower(btrim(regexp_replace(legacy_code, '\s+'::text, ' '::text, 'g'::text)))))),
    CONSTRAINT correction_reason_legacy_codes_source_check CHECK ((source = ANY (ARRAY['adjust'::text, 'found'::text])))
);


--
-- Name: correction_reasons; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.correction_reasons (
    code text NOT NULL,
    label_en text NOT NULL,
    label_es text NOT NULL,
    applies_to text[] NOT NULL,
    adjust_sign text DEFAULT 'any'::text NOT NULL,
    note_required boolean DEFAULT false NOT NULL,
    active boolean DEFAULT true NOT NULL,
    sort_order smallint NOT NULL,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    removal_allowed boolean DEFAULT false NOT NULL,
    removal_destination boolean DEFAULT false NOT NULL,
    sales_order_required boolean DEFAULT false NOT NULL,
    CONSTRAINT correction_reasons_adjust_sign_check CHECK ((adjust_sign = ANY (ARRAY['any'::text, 'positive'::text, 'negative'::text]))),
    CONSTRAINT correction_reasons_applies_to_check CHECK (((cardinality(applies_to) > 0) AND (applies_to <@ ARRAY['adjust'::text, 'found'::text, 'void'::text, 'rename_lot'::text, 'update_supplier_lot'::text, 'resolve_exception'::text]))),
    CONSTRAINT correction_reasons_code_check CHECK ((code ~ '^[a-z][a-z0-9_]{1,39}$'::text)),
    CONSTRAINT correction_reasons_destination_is_allowed CHECK (((NOT removal_destination) OR removal_allowed)),
    CONSTRAINT correction_reasons_destination_removes CHECK (((NOT removal_destination) OR ((adjust_sign = 'negative'::text) AND ('adjust'::text = ANY (applies_to))))),
    CONSTRAINT correction_reasons_label_en_check CHECK ((btrim(label_en) <> ''::text)),
    CONSTRAINT correction_reasons_label_es_check CHECK ((btrim(label_es) <> ''::text)),
    CONSTRAINT correction_reasons_order_needs_destination CHECK (((NOT sales_order_required) OR removal_destination)),
    CONSTRAINT correction_reasons_removal_can_remove CHECK (((NOT removal_allowed) OR ((adjust_sign <> 'positive'::text) AND ('adjust'::text = ANY (applies_to)))))
);


--
-- Name: current_certifications; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.current_certifications AS
 SELECT DISTINCT ON (business_date) id AS certification_id,
    business_date,
    certified_at,
    operator_id,
    source_type,
    source_message_id,
    notes,
    supersedes_certification_id,
    correction_reason,
    created_at
   FROM public.certifications
  ORDER BY business_date, created_at DESC, id DESC;


--
-- Name: customer_aliases; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.customer_aliases (
    id integer NOT NULL,
    customer_id integer NOT NULL,
    alias text NOT NULL,
    created_at timestamp with time zone DEFAULT now()
);


--
-- Name: customer_aliases_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.customer_aliases_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: customer_aliases_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.customer_aliases_id_seq OWNED BY public.customer_aliases.id;


--
-- Name: customer_product_aliases; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.customer_product_aliases (
    id integer NOT NULL,
    customer_id integer NOT NULL,
    customer_item_code text,
    customer_description text,
    product_id integer NOT NULL,
    case_size_lb numeric(14,4),
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    created_by text,
    updated_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    alias_key text GENERATED ALWAYS AS (lower(regexp_replace(btrim(COALESCE(customer_item_code, customer_description)), '\s+'::text, ' '::text, 'g'::text))) STORED,
    CONSTRAINT customer_product_aliases_case_size_lb_check CHECK ((case_size_lb > (0)::numeric)),
    CONSTRAINT customer_product_aliases_check CHECK (((customer_item_code IS NOT NULL) OR (customer_description IS NOT NULL)))
);


--
-- Name: customer_product_aliases_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.customer_product_aliases ALTER COLUMN id ADD GENERATED BY DEFAULT AS IDENTITY (
    SEQUENCE NAME public.customer_product_aliases_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: customers; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.customers (
    id integer NOT NULL,
    name text NOT NULL,
    contact_name text,
    email text,
    phone text,
    address text,
    notes text,
    active boolean DEFAULT true,
    created_at timestamp with time zone DEFAULT now(),
    updated_at timestamp with time zone DEFAULT now(),
    notes_es text,
    ticket_id bigint
);


--
-- Name: customers_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.customers_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: customers_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.customers_id_seq OWNED BY public.customers.id;


--
-- Name: exceptions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.exceptions (
    id bigint NOT NULL,
    kind text NOT NULL,
    status text DEFAULT 'open'::text NOT NULL,
    severity text NOT NULL,
    product_id integer,
    lot_id integer,
    transaction_id integer,
    sales_order_id integer,
    shipment_id integer,
    receipt_number text,
    ticket_id bigint,
    detail jsonb DEFAULT '{}'::jsonb NOT NULL,
    owner_actor_id integer,
    opened_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    due_at timestamp with time zone,
    escalated_at timestamp with time zone,
    resolved_at timestamp with time zone,
    resolved_by_actor_id integer,
    resolution_kind text,
    resolution_note text,
    resolution_ticket_id bigint,
    resolution_receipt_number text,
    CONSTRAINT exceptions_detail_check CHECK ((jsonb_typeof(detail) = 'object'::text)),
    CONSTRAINT exceptions_escalated_needs_time CHECK (((status <> 'escalated'::text) OR (escalated_at IS NOT NULL))),
    CONSTRAINT exceptions_kind_check CHECK (((kind = ANY (ARRAY['SHORTAGE'::text, 'UNIDENTIFIED_LOT'::text, 'LARGE_CORRECTION'::text, 'LATE_ENTRY'::text, 'SHIPMENT_PROOF_MISSING'::text, 'NEGATIVE_BALANCE'::text, 'POSSIBLE_DUPLICATE_ACK'::text, 'UNSHIPPED_PAST_DUE'::text, 'SUNSHINE_INVOICE_PENDING'::text, 'SHIFT_DISCREPANCY'::text])) OR (kind = 'PRE_MAKE_ADJUST'::text) OR (kind = 'BOL_PHOTO_MISSING'::text) OR (kind = 'KOSHER_ATTESTATION'::text) OR (kind = 'ASSISTANT_OFFLINE'::text))),
    CONSTRAINT exceptions_resolved_needs_time CHECK (((status <> ALL (ARRAY['resolved'::text, 'waived'::text])) OR (resolved_at IS NOT NULL))),
    CONSTRAINT exceptions_severity_check CHECK ((severity = ANY (ARRAY['info'::text, 'warn'::text, 'block'::text]))),
    CONSTRAINT exceptions_status_check CHECK ((status = ANY (ARRAY['open'::text, 'resolved'::text, 'waived'::text, 'escalated'::text])))
);


--
-- Name: exceptions_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.exceptions ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.exceptions_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: expected_receipts; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.expected_receipts (
    id integer NOT NULL,
    product_id integer NOT NULL,
    supplier_id integer NOT NULL,
    expected_qty numeric(14,4) NOT NULL,
    expected_date date,
    reference_number text,
    notes text,
    status text DEFAULT 'open'::text NOT NULL,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    created_by text,
    updated_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    source_document_id integer,
    ticket_id bigint,
    CONSTRAINT expected_receipts_expected_qty_check CHECK ((expected_qty > (0)::numeric)),
    CONSTRAINT expected_receipts_status_check CHECK ((status = ANY (ARRAY['open'::text, 'closed'::text, 'cancelled'::text])))
);


--
-- Name: expected_receipts_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.expected_receipts ALTER COLUMN id ADD GENERATED BY DEFAULT AS IDENTITY (
    SEQUENCE NAME public.expected_receipts_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: ingredient_lot_consumption; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.ingredient_lot_consumption (
    id integer NOT NULL,
    transaction_id integer,
    ingredient_product_id integer,
    ingredient_lot_id integer,
    quantity_lb numeric(14,4) NOT NULL,
    created_at timestamp without time zone DEFAULT clock_timestamp() NOT NULL,
    created_at_source text DEFAULT 'database'::text NOT NULL
);


--
-- Name: ingredient_lot_consumption_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.ingredient_lot_consumption_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: ingredient_lot_consumption_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.ingredient_lot_consumption_id_seq OWNED BY public.ingredient_lot_consumption.id;


--
-- Name: inventory_adjustments; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.inventory_adjustments (
    id integer NOT NULL,
    lot_id integer,
    product_id integer NOT NULL,
    new_lot_code character varying(50),
    adjustment_type character varying(50) NOT NULL,
    quantity_before numeric(12,2),
    quantity_adjustment numeric(12,2) NOT NULL,
    quantity_after numeric(12,2) NOT NULL,
    uom character varying(20) NOT NULL,
    reason_code character varying(50) NOT NULL,
    reason_notes text,
    found_location character varying(200),
    estimated_age character varying(50),
    suspected_supplier character varying(200),
    suspected_receive_date date,
    adjusted_by character varying(100),
    adjusted_at timestamp with time zone DEFAULT now(),
    inventory_count_id integer,
    reason_notes_es text,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    created_at_source text DEFAULT 'database'::text NOT NULL
);


--
-- Name: inventory_adjustments_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.inventory_adjustments_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: inventory_adjustments_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.inventory_adjustments_id_seq OWNED BY public.inventory_adjustments.id;


--
-- Name: inventory_snapshots; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.inventory_snapshots (
    id bigint NOT NULL,
    taken_at timestamp with time zone NOT NULL,
    plant_date date NOT NULL,
    job_run_id bigint NOT NULL,
    lot_id integer NOT NULL,
    product_id integer NOT NULL,
    quantity_lb numeric(14,4) NOT NULL
);


--
-- Name: inventory_snapshots_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.inventory_snapshots ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.inventory_snapshots_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: inventory_summary; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.inventory_summary AS
SELECT
    NULL::integer AS id,
    NULL::text AS name,
    NULL::text AS type,
    NULL::numeric AS on_hand;


--
-- Name: key_actor_sessions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.key_actor_sessions (
    id bigint NOT NULL,
    token_hash text NOT NULL,
    actor_id integer NOT NULL,
    actor_key_hash text NOT NULL,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    last_seen_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    expires_at timestamp with time zone NOT NULL,
    ended_at timestamp with time zone,
    ended_reason text,
    device_id bigint,
    CONSTRAINT key_actor_sessions_check CHECK (((ended_at IS NULL) = (ended_reason IS NULL))),
    CONSTRAINT key_actor_sessions_ended_reason_check CHECK ((ended_reason = ANY (ARRAY['idle'::text, 'logout'::text, 'revoked'::text])))
);


--
-- Name: key_actor_sessions_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.key_actor_sessions ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.key_actor_sessions_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: key_device_attempts; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.key_device_attempts (
    id bigint NOT NULL,
    device_id bigint,
    ok boolean NOT NULL,
    attempted_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL
);


--
-- Name: key_device_attempts_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.key_device_attempts ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.key_device_attempts_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: key_device_audit; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.key_device_audit (
    id bigint NOT NULL,
    actor_id integer NOT NULL,
    device_id bigint,
    action text NOT NULL,
    by_actor_id integer,
    at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    CONSTRAINT key_device_audit_action_check CHECK ((action = ANY (ARRAY['enroll'::text, 'pin_change'::text, 'pin_reset'::text, 'pin_reset_set'::text, 'revoke'::text, 'remove_access'::text, 'deactivate'::text, 'reactivate'::text, 'blocked'::text])))
);


--
-- Name: key_device_audit_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.key_device_audit ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.key_device_audit_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: key_devices; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.key_devices (
    id bigint NOT NULL,
    actor_id integer NOT NULL,
    secret_hash text NOT NULL,
    actor_key_hash text NOT NULL,
    label text NOT NULL,
    pin_hash text,
    pin_salt text,
    pin_iterations integer,
    pin_set_at timestamp with time zone,
    pin_reset_until timestamp with time zone,
    failed_count integer DEFAULT 0 NOT NULL,
    locked_until timestamp with time zone,
    enrolled_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    last_used_at timestamp with time zone,
    revoked_at timestamp with time zone,
    revoked_reason text,
    revoked_by integer,
    CONSTRAINT key_devices_check CHECK (((revoked_at IS NULL) = (revoked_reason IS NULL))),
    CONSTRAINT key_devices_check1 CHECK ((((pin_hash IS NULL) = (pin_salt IS NULL)) AND ((pin_hash IS NULL) = (pin_iterations IS NULL)))),
    CONSTRAINT key_devices_failed_count_check CHECK ((failed_count >= 0)),
    CONSTRAINT key_devices_label_check CHECK (((char_length(label) >= 1) AND (char_length(label) <= 60))),
    CONSTRAINT key_devices_pin_hash_check CHECK (((pin_hash IS NULL) OR (length(pin_hash) = 64))),
    CONSTRAINT key_devices_pin_iterations_check CHECK (((pin_iterations IS NULL) OR (pin_iterations >= 1000))),
    CONSTRAINT key_devices_pin_salt_check CHECK (((pin_salt IS NULL) OR (length(pin_salt) = 32))),
    CONSTRAINT key_devices_revoked_reason_check CHECK ((revoked_reason = ANY (ARRAY['owner'::text, 'self'::text, 'replaced'::text, 'key_rotated'::text, 'deactivated'::text, 'access_removed'::text]))),
    CONSTRAINT key_devices_secret_hash_check CHECK ((length(secret_hash) = 64))
);


--
-- Name: key_devices_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.key_devices ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.key_devices_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: key_session_attempts; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.key_session_attempts (
    id bigint NOT NULL,
    source_hash text NOT NULL,
    ok boolean NOT NULL,
    attempted_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL
);


--
-- Name: key_session_attempts_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.key_session_attempts ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.key_session_attempts_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: ledger_corrections; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.ledger_corrections (
    id uuid DEFAULT gen_random_uuid() NOT NULL,
    target_table text NOT NULL,
    target_id bigint NOT NULL,
    event_type text NOT NULL,
    previous_values jsonb NOT NULL,
    replacement_values jsonb NOT NULL,
    reason text NOT NULL,
    operator_id text DEFAULT 'legacy-shared-key'::text NOT NULL,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    created_at_source text DEFAULT 'database'::text NOT NULL,
    entered_by_actor_id integer,
    CONSTRAINT ledger_corrections_event_type_check CHECK ((event_type = ANY (ARRAY['amend'::text, 'void'::text, 'restore'::text]))),
    CONSTRAINT ledger_corrections_previous_values_check CHECK ((jsonb_typeof(previous_values) = 'object'::text)),
    CONSTRAINT ledger_corrections_reason_check CHECK ((btrim(reason) <> ''::text)),
    CONSTRAINT ledger_corrections_replacement_values_check CHECK ((jsonb_typeof(replacement_values) = 'object'::text)),
    CONSTRAINT ledger_corrections_supported_target CHECK ((target_table = ANY (ARRAY['transactions'::text, 'transaction_lines'::text])))
);


--
-- Name: transaction_lines; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.transaction_lines (
    id integer NOT NULL,
    transaction_id integer NOT NULL,
    product_id integer NOT NULL,
    lot_id integer NOT NULL,
    quantity_lb numeric(14,4) NOT NULL,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    created_at_source text DEFAULT 'database'::text NOT NULL
);


--
-- Name: ledger_current_transaction_lines; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.ledger_current_transaction_lines AS
 SELECT tl.id,
    tl.transaction_id,
    COALESCE(((correction.replacement_values ->> 'product_id'::text))::integer, tl.product_id) AS product_id,
    COALESCE(((correction.replacement_values ->> 'lot_id'::text))::integer, tl.lot_id) AS lot_id,
    COALESCE(((correction.replacement_values ->> 'quantity_lb'::text))::numeric, tl.quantity_lb) AS quantity_lb,
    tl.created_at,
    tl.created_at_source,
    correction.id AS latest_correction_id,
    correction.created_at AS latest_correction_created_at,
    correction.operator_id AS latest_correction_operator_id,
    (to_jsonb(tl.*) || COALESCE(correction.replacement_values, '{}'::jsonb)) AS effective_record
   FROM (public.transaction_lines tl
     LEFT JOIN LATERAL ( SELECT c.id,
            c.target_table,
            c.target_id,
            c.event_type,
            c.previous_values,
            c.replacement_values,
            c.reason,
            c.operator_id,
            c.created_at,
            c.created_at_source
           FROM public.ledger_corrections c
          WHERE ((c.target_table = 'transaction_lines'::text) AND (c.target_id = tl.id))
          ORDER BY c.created_at DESC, c.id DESC
         LIMIT 1) correction ON (true));


--
-- Name: transactions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.transactions (
    id integer NOT NULL,
    type text NOT NULL,
    "timestamp" timestamp without time zone DEFAULT now(),
    notes text,
    bol_reference text,
    shipper_name text,
    shipper_code text,
    cases_received integer,
    case_size_lb numeric(10,2),
    customer_name text,
    order_reference text,
    adjust_reason text,
    adjust_reason_es text,
    status text DEFAULT 'posted'::text NOT NULL,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    created_at_source text DEFAULT 'database'::text NOT NULL,
    occurred_at timestamp with time zone NOT NULL,
    business_date date NOT NULL,
    operator_id text DEFAULT 'legacy-shared-key'::text NOT NULL,
    expected_receipt_id integer,
    entry_backfilled boolean DEFAULT false NOT NULL,
    receipt_number text,
    ticket_id bigint,
    reason_code text,
    supplier_id integer,
    entered_by_actor_id integer,
    kosher_tier text DEFAULT 'regular'::text NOT NULL,
    kosher_attested_by_actor_id integer,
    kosher_attested_at timestamp with time zone,
    transaction_kosher_downgrade boolean DEFAULT false NOT NULL,
    CONSTRAINT transactions_kosher_tier_check CHECK ((kosher_tier = ANY (ARRAY['regular'::text, 'extra_kosher'::text])))
);


--
-- Name: ledger_current_transactions; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.ledger_current_transactions AS
 SELECT t.id,
    t.type,
    t."timestamp",
    t.notes,
    t.bol_reference,
    t.shipper_name,
    t.shipper_code,
    t.cases_received,
    t.case_size_lb,
    t.customer_name,
    t.order_reference,
    t.adjust_reason,
    t.adjust_reason_es,
    t.status,
    t.created_at,
    t.created_at_source,
    t.occurred_at,
    t.business_date,
    t.operator_id,
        CASE
            WHEN (correction.event_type = 'void'::text) THEN 'voided'::text
            WHEN (correction.event_type = 'restore'::text) THEN 'posted'::text
            WHEN (correction.event_type = 'amend'::text) THEN COALESCE((correction.replacement_values ->> 'status'::text), t.status, 'posted'::text)
            ELSE COALESCE(t.status, 'posted'::text)
        END AS effective_status,
    correction.id AS latest_correction_id,
    correction.event_type AS latest_correction_type,
    correction.created_at AS latest_correction_created_at,
    correction.operator_id AS latest_correction_operator_id,
    correction.replacement_values AS latest_replacement_values,
    ((to_jsonb(t.*) || COALESCE(correction.replacement_values, '{}'::jsonb)) || jsonb_build_object('status',
        CASE
            WHEN (correction.event_type = 'void'::text) THEN 'voided'::text
            WHEN (correction.event_type = 'restore'::text) THEN 'posted'::text
            WHEN (correction.event_type = 'amend'::text) THEN COALESCE((correction.replacement_values ->> 'status'::text), t.status, 'posted'::text)
            ELSE COALESCE(t.status, 'posted'::text)
        END)) AS effective_record,
    t.reason_code,
    t.entered_by_actor_id
   FROM (public.transactions t
     LEFT JOIN LATERAL ( SELECT c.id,
            c.target_table,
            c.target_id,
            c.event_type,
            c.previous_values,
            c.replacement_values,
            c.reason,
            c.operator_id,
            c.created_at,
            c.created_at_source
           FROM public.ledger_corrections c
          WHERE ((c.target_table = 'transactions'::text) AND (c.target_id = t.id))
          ORDER BY c.created_at DESC, c.id DESC
         LIMIT 1) correction ON (true));


--
-- Name: line_capacity_modes; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.line_capacity_modes (
    id integer NOT NULL,
    line_id integer NOT NULL,
    mode_name text NOT NULL,
    workers_required integer NOT NULL,
    batches_per_day integer,
    pallets_per_day integer,
    bags_per_day integer,
    pack_size_lb numeric,
    is_default boolean DEFAULT false,
    notes text
);


--
-- Name: line_capacity_modes_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.line_capacity_modes_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: line_capacity_modes_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.line_capacity_modes_id_seq OWNED BY public.line_capacity_modes.id;


--
-- Name: lot_balances; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.lot_balances AS
SELECT
    NULL::integer AS id,
    NULL::text AS lot_code,
    NULL::timestamp without time zone AS created_at,
    NULL::text AS product,
    NULL::text AS type,
    NULL::numeric AS balance;


--
-- Name: lot_events; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.lot_events (
    id bigint NOT NULL,
    lot_id integer NOT NULL,
    event text NOT NULL,
    old jsonb,
    new jsonb,
    reason_code text,
    happened_at timestamp with time zone NOT NULL,
    entered_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    entered_by_actor_id integer,
    ticket_id bigint,
    transaction_id integer,
    CONSTRAINT lot_events_event_check CHECK ((event = ANY (ARRAY['rename'::text, 'supplier_lot'::text, 'identified'::text, 'move'::text, 'ownership'::text, 'kosher_downgrade'::text])))
);


--
-- Name: lot_events_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.lot_events ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.lot_events_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: lot_moves; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.lot_moves (
    id bigint NOT NULL,
    lot_id integer NOT NULL,
    lot_code text NOT NULL,
    to_location text NOT NULL,
    moved_at timestamp with time zone NOT NULL,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    actor_id integer,
    ticket_id bigint NOT NULL,
    method text NOT NULL,
    value text NOT NULL,
    CONSTRAINT lot_moves_method_check CHECK ((method = ANY (ARRAY['last4'::text, 'full_code'::text, 'scan'::text]))),
    CONSTRAINT lot_moves_to_location_check CHECK ((to_location = ANY (ARRAY['storage'::text, 'staging'::text, 'production'::text]))),
    CONSTRAINT lot_moves_value_check CHECK ((btrim(value) <> ''::text))
);


--
-- Name: lot_moves_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.lot_moves ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.lot_moves_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: lot_reassignments; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.lot_reassignments (
    id integer NOT NULL,
    lot_id integer NOT NULL,
    lot_code character varying(50) NOT NULL,
    from_product_id integer NOT NULL,
    from_product_name character varying(200) NOT NULL,
    to_product_id integer NOT NULL,
    to_product_name character varying(200) NOT NULL,
    quantity_affected numeric(12,2) NOT NULL,
    uom character varying(20) NOT NULL,
    reason_code character varying(50) NOT NULL,
    reason_notes text,
    reassigned_by character varying(100),
    reassigned_at timestamp with time zone DEFAULT now(),
    original_receive_id integer,
    reason_notes_es text,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    created_at_source text DEFAULT 'database'::text NOT NULL
);


--
-- Name: lot_reassignments_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.lot_reassignments_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: lot_reassignments_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.lot_reassignments_id_seq OWNED BY public.lot_reassignments.id;


--
-- Name: lot_supplier_codes; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.lot_supplier_codes (
    id integer NOT NULL,
    lot_id integer NOT NULL,
    supplier_lot_code text,
    supplier_name text,
    quantity_lb numeric,
    notes text,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    created_at_source text DEFAULT 'database'::text NOT NULL,
    supplier_id integer
);


--
-- Name: lot_supplier_codes_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.lot_supplier_codes_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: lot_supplier_codes_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.lot_supplier_codes_id_seq OWNED BY public.lot_supplier_codes.id;


--
-- Name: lots; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.lots (
    id integer NOT NULL,
    product_id integer NOT NULL,
    lot_code text NOT NULL,
    created_at timestamp without time zone DEFAULT clock_timestamp() NOT NULL,
    entry_source character varying(30) DEFAULT 'received'::character varying,
    entry_source_notes text,
    estimated_age character varying(50),
    found_location character varying(200),
    entry_source_notes_es text,
    status text DEFAULT 'active'::text,
    merged_into_lot_id integer,
    merged_at timestamp with time zone,
    merge_reason text,
    supplier_lot_code text,
    lot_type text,
    received_at timestamp with time zone,
    created_at_source text DEFAULT 'database'::text NOT NULL,
    lot_uuid uuid DEFAULT gen_random_uuid() NOT NULL,
    identity_status text,
    identify_by date,
    supplier_id integer,
    kosher_tier text DEFAULT 'regular'::text NOT NULL,
    kosher_attested_by_actor_id integer,
    kosher_attested_at timestamp with time zone,
    CONSTRAINT lots_identity_status_check CHECK ((identity_status = ANY (ARRAY['identified'::text, 'unidentified'::text]))),
    CONSTRAINT lots_kosher_tier_check CHECK ((kosher_tier = ANY (ARRAY['regular'::text, 'extra_kosher'::text])))
);


--
-- Name: lots_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.lots_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: lots_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.lots_id_seq OWNED BY public.lots.id;


--
-- Name: low_stock_alerts; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.low_stock_alerts AS
SELECT
    NULL::integer AS id,
    NULL::text AS name,
    NULL::numeric AS on_hand;


--
-- Name: migration_markers; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.migration_markers (
    name text NOT NULL,
    applied_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL
);


--
-- Name: notes; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.notes (
    id integer NOT NULL,
    category text NOT NULL,
    title text NOT NULL,
    body text DEFAULT ''::text,
    priority text DEFAULT 'normal'::text NOT NULL,
    status text DEFAULT 'open'::text NOT NULL,
    due_date date,
    entity_type text,
    entity_id text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT notes_category_check CHECK ((category = ANY (ARRAY['note'::text, 'todo'::text, 'reminder'::text]))),
    CONSTRAINT notes_priority_check CHECK ((priority = ANY (ARRAY['low'::text, 'normal'::text, 'high'::text]))),
    CONSTRAINT notes_status_check CHECK ((status = ANY (ARRAY['open'::text, 'done'::text, 'dismissed'::text])))
);


--
-- Name: notes_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.notes_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: notes_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.notes_id_seq OWNED BY public.notes.id;


--
-- Name: oauth_tokens; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.oauth_tokens (
    id integer NOT NULL,
    email text NOT NULL,
    access_token text NOT NULL,
    refresh_token text NOT NULL,
    token_expiry timestamp without time zone NOT NULL,
    created_at timestamp without time zone DEFAULT now(),
    updated_at timestamp without time zone DEFAULT now()
);


--
-- Name: oauth_tokens_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.oauth_tokens_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: oauth_tokens_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.oauth_tokens_id_seq OWNED BY public.oauth_tokens.id;


--
-- Name: open_orders_summary; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.open_orders_summary AS
SELECT
    NULL::integer AS id,
    NULL::text AS order_number,
    NULL::text AS customer,
    NULL::date AS order_date,
    NULL::date AS requested_ship_date,
    NULL::text AS status,
    NULL::bigint AS line_count,
    NULL::numeric AS total_lb_ordered,
    NULL::numeric AS total_lb_shipped,
    NULL::numeric AS remaining_lb,
    NULL::boolean AS overdue;


--
-- Name: products; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.products (
    id integer NOT NULL,
    name text NOT NULL,
    type text DEFAULT 'ingredient'::text NOT NULL,
    default_batch_lb numeric(14,4),
    active boolean,
    odoo_code text,
    uom text,
    yield_25lb_cases integer,
    yield_10lb_cases integer,
    yield_retail_cases integer,
    yield_retail_bags integer,
    retail_bag_oz numeric(5,2),
    bags_per_case integer,
    brand text,
    verification_status character varying(20) DEFAULT 'verified'::character varying,
    verification_notes text,
    created_via character varying(50),
    verified_by character varying(100),
    verified_at timestamp with time zone,
    production_context character varying(20) DEFAULT 'standard'::character varying,
    customer_id uuid,
    customer_name character varying(200),
    has_bom boolean DEFAULT false,
    bom_status character varying(50) DEFAULT 'none'::character varying,
    product_category character varying(100),
    pack_size_lbs numeric(10,2),
    units_per_case integer,
    shelf_life_days integer,
    storage_type character varying(50) DEFAULT 'ambient'::character varying,
    default_case_weight_lb numeric,
    verification_notes_es text,
    label_type text DEFAULT 'house'::text,
    yield_multiplier double precision DEFAULT 1.0,
    case_size_lb numeric(14,4),
    parent_batch_product_id integer,
    is_service boolean DEFAULT false NOT NULL,
    is_copack boolean DEFAULT false NOT NULL,
    no_production boolean DEFAULT false NOT NULL,
    pack_format text,
    low_stock_threshold numeric,
    kosher_tier text DEFAULT 'regular'::text NOT NULL,
    requires_extra_kosher_oats boolean DEFAULT false NOT NULL,
    archived_at timestamp with time zone,
    archived_by text,
    CONSTRAINT products_kosher_tier_check CHECK ((kosher_tier = ANY (ARRAY['regular'::text, 'extra_kosher'::text]))),
    CONSTRAINT products_low_stock_threshold_check CHECK (((low_stock_threshold IS NULL) OR (low_stock_threshold >= (0)::numeric))),
    CONSTRAINT products_pack_format_check CHECK (((pack_format IS NULL) OR (pack_format = ANY (ARRAY['10lb'::text, '25lb'::text, 'bagged'::text])))),
    CONSTRAINT products_type_check CHECK ((type = ANY (ARRAY['ingredient'::text, 'packaging'::text, 'batch'::text, 'finished'::text, 'consumable'::text])))
);


--
-- Name: sales_order_lines; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.sales_order_lines (
    id integer NOT NULL,
    sales_order_id integer NOT NULL,
    product_id integer NOT NULL,
    quantity_lb numeric(14,4) NOT NULL,
    quantity_shipped_lb numeric(14,4) DEFAULT 0 NOT NULL,
    unit_price numeric(10,4),
    line_status text DEFAULT 'pending'::text NOT NULL,
    notes text,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    notes_es text,
    created_at_source text DEFAULT 'database'::text NOT NULL,
    ordered_quantity numeric,
    ordered_unit text,
    ordered_case_weight_lb numeric,
    amount numeric(18,2),
    ticket_id bigint,
    CONSTRAINT sales_order_lines_line_status_check CHECK ((line_status = ANY (ARRAY['pending'::text, 'partial'::text, 'fulfilled'::text, 'cancelled'::text]))),
    CONSTRAINT sales_order_lines_quantity_lb_check CHECK ((quantity_lb >= (0)::numeric)),
    CONSTRAINT sales_order_lines_quantity_shipped_lb_check CHECK ((quantity_shipped_lb >= (0)::numeric))
);


--
-- Name: sales_orders; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.sales_orders (
    id integer NOT NULL,
    order_number text NOT NULL,
    customer_id integer NOT NULL,
    order_date date DEFAULT ((now() AT TIME ZONE 'America/New_York'::text))::date NOT NULL,
    requested_ship_date date,
    status text DEFAULT 'new'::text NOT NULL,
    notes text,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    updated_at timestamp with time zone DEFAULT now(),
    notes_es text,
    created_at_source text DEFAULT 'database'::text NOT NULL,
    customer_po text,
    source_document_id integer,
    state text DEFAULT 'open'::text NOT NULL,
    state_reason text,
    state_note text,
    state_changed_at timestamp with time zone,
    state_changed_by text,
    related_so_id integer,
    status_before_exit text,
    external_order_reference text,
    ticket_id bigint,
    CONSTRAINT sales_orders_external_reference_trimmed_check CHECK ((external_order_reference = btrim(external_order_reference))),
    CONSTRAINT sales_orders_state_check CHECK ((state = ANY (ARRAY['open'::text, 'closed'::text, 'cancelled'::text]))),
    CONSTRAINT sales_orders_state_reason_check CHECK (((state_reason IS NULL) OR (state_reason = ANY (ARRAY['shipped_recorded'::text, 'shipped_not_recorded'::text, 'short_closed'::text, 'customer_cancelled'::text, 'cns_declined'::text, 'duplicate'::text, 'superseded'::text, 'other'::text])))),
    CONSTRAINT sales_orders_state_reason_matches_state CHECK (((((state = 'open'::text) AND (state_reason IS NULL)) OR ((state = 'closed'::text) AND (state_reason IS NOT NULL) AND (state_reason = ANY (ARRAY['shipped_recorded'::text, 'shipped_not_recorded'::text, 'short_closed'::text]))) OR ((state = 'cancelled'::text) AND (state_reason IS NOT NULL) AND (state_reason = ANY (ARRAY['customer_cancelled'::text, 'cns_declined'::text, 'duplicate'::text, 'superseded'::text, 'other'::text])))) IS TRUE)),
    CONSTRAINT sales_orders_status_check CHECK ((status = ANY (ARRAY['new'::text, 'confirmed'::text, 'in_production'::text, 'ready'::text, 'shipped'::text, 'partial_ship'::text, 'invoiced'::text, 'cancelled'::text])))
);


--
-- Name: order_line_details; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.order_line_details AS
 SELECT so.id AS order_id,
    so.order_number,
    c.name AS customer,
    so.status AS order_status,
    so.requested_ship_date,
    sol.id AS line_id,
    p.name AS product,
    sol.quantity_lb,
    sol.quantity_shipped_lb,
    (sol.quantity_lb - sol.quantity_shipped_lb) AS remaining_lb,
    sol.unit_price,
    sol.line_status
   FROM (((public.sales_orders so
     JOIN public.customers c ON ((c.id = so.customer_id)))
     JOIN public.sales_order_lines sol ON ((sol.sales_order_id = so.id)))
     JOIN public.products p ON ((p.id = sol.product_id)))
  ORDER BY so.order_number, sol.id;


--
-- Name: person_choices; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.person_choices (
    actor_id integer NOT NULL,
    display_name text NOT NULL,
    role_label text NOT NULL,
    sort_order integer NOT NULL,
    active boolean DEFAULT true NOT NULL,
    CONSTRAINT person_choices_display_name_check CHECK (((char_length(display_name) >= 1) AND (char_length(display_name) <= 40))),
    CONSTRAINT person_choices_role_label_check CHECK (((char_length(role_label) >= 1) AND (char_length(role_label) <= 40)))
);


--
-- Name: product_allergens; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.product_allergens (
    id integer NOT NULL,
    product_id integer NOT NULL,
    allergen_id integer NOT NULL,
    notes text
);


--
-- Name: product_allergens_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.product_allergens_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: product_allergens_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.product_allergens_id_seq OWNED BY public.product_allergens.id;


--
-- Name: product_bom; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.product_bom (
    id integer NOT NULL,
    finished_product_id integer NOT NULL,
    component_product_id integer NOT NULL,
    quantity numeric(10,4) NOT NULL,
    uom text DEFAULT 'lb'::text,
    created_at timestamp without time zone DEFAULT now()
);


--
-- Name: product_bom_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.product_bom_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: product_bom_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.product_bom_id_seq OWNED BY public.product_bom.id;


--
-- Name: product_line_assignments; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.product_line_assignments (
    id integer NOT NULL,
    product_id integer NOT NULL,
    line_id integer NOT NULL
);


--
-- Name: product_line_assignments_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.product_line_assignments_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: product_line_assignments_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.product_line_assignments_id_seq OWNED BY public.product_line_assignments.id;


--
-- Name: product_verification_history; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.product_verification_history (
    id integer NOT NULL,
    product_id integer NOT NULL,
    from_status character varying(20),
    to_status character varying(20) NOT NULL,
    action character varying(50) NOT NULL,
    action_notes text,
    old_name character varying(200),
    new_name character varying(200),
    merged_into_product_id integer,
    performed_by character varying(100),
    performed_at timestamp with time zone DEFAULT now(),
    action_notes_es text
);


--
-- Name: product_verification_history_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.product_verification_history_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: product_verification_history_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.product_verification_history_id_seq OWNED BY public.product_verification_history.id;


--
-- Name: production_history; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.production_history AS
SELECT
    NULL::integer AS id,
    NULL::timestamp without time zone AS "timestamp",
    NULL::text AS product,
    NULL::text AS lot_code,
    NULL::numeric AS quantity_made;


--
-- Name: production_lines; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.production_lines (
    id integer NOT NULL,
    name text NOT NULL,
    line_code text NOT NULL,
    active boolean DEFAULT true
);


--
-- Name: production_lines_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.production_lines_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: production_lines_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.production_lines_id_seq OWNED BY public.production_lines.id;


--
-- Name: production_runs; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.production_runs (
    id integer NOT NULL,
    product_id integer NOT NULL,
    planned_qty_lb numeric(14,4) NOT NULL,
    planned_qty numeric(14,4),
    planned_unit text,
    case_size_lb_used numeric(14,4),
    planned_date date NOT NULL,
    line_id integer,
    status text DEFAULT 'planned'::text NOT NULL,
    notes text,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    updated_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    completed_at timestamp with time zone,
    created_by text,
    updated_by text,
    completed_by text,
    run_type text DEFAULT 'pack'::text NOT NULL,
    pan_yield_lb_used numeric(14,4),
    CONSTRAINT production_runs_case_size_lb_used_check CHECK (((case_size_lb_used IS NULL) OR (case_size_lb_used > (0)::numeric))),
    CONSTRAINT production_runs_pan_yield_lb_used_check CHECK (((pan_yield_lb_used IS NULL) OR (pan_yield_lb_used > (0)::numeric))),
    CONSTRAINT production_runs_planned_qty_check CHECK (((planned_qty IS NULL) OR (planned_qty > (0)::numeric))),
    CONSTRAINT production_runs_planned_qty_lb_check CHECK ((planned_qty_lb > (0)::numeric)),
    CONSTRAINT production_runs_planned_unit_check CHECK (((planned_unit IS NULL) OR (planned_unit = ANY (ARRAY['cases'::text, 'lb'::text, 'pans'::text])))),
    CONSTRAINT production_runs_run_type_check CHECK ((run_type = ANY (ARRAY['bake'::text, 'pack'::text, 'coconut'::text, 'other'::text]))),
    CONSTRAINT production_runs_status_check CHECK ((status = ANY (ARRAY['planned'::text, 'in_progress'::text, 'done'::text, 'cancelled'::text])))
);


--
-- Name: production_runs_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.production_runs_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: production_runs_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.production_runs_id_seq OWNED BY public.production_runs.id;


--
-- Name: production_schedule; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.production_schedule (
    id integer NOT NULL,
    schedule_date date NOT NULL,
    line_id integer NOT NULL,
    product_id integer NOT NULL,
    planned_batches integer,
    planned_quantity_lb numeric,
    planned_bags integer,
    workers_assigned integer NOT NULL,
    status text DEFAULT 'planned'::text,
    linked_order_numbers text[],
    overproduction_lb numeric DEFAULT 0,
    overproduction_reason text,
    notes text,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    confirmed_at timestamp with time zone,
    created_at_source text DEFAULT 'database'::text NOT NULL,
    CONSTRAINT production_schedule_status_check CHECK ((status = ANY (ARRAY['planned'::text, 'confirmed'::text, 'in_progress'::text, 'completed'::text, 'cancelled'::text])))
);


--
-- Name: production_schedule_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.production_schedule_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: production_schedule_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.production_schedule_id_seq OWNED BY public.production_schedule.id;


--
-- Name: products_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.products_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: products_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.products_id_seq OWNED BY public.products.id;


--
-- Name: purchase_documents; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.purchase_documents (
    id integer NOT NULL,
    storage_bucket text DEFAULT 'purchase-documents'::text NOT NULL,
    storage_path text NOT NULL,
    original_filename text,
    mime_type text NOT NULL,
    file_sha256 text NOT NULL,
    byte_size integer NOT NULL,
    extraction jsonb,
    extraction_model text,
    status text DEFAULT 'uploaded'::text NOT NULL,
    approved_at timestamp with time zone,
    uploaded_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    created_by text,
    document_kind text DEFAULT 'purchase'::text NOT NULL,
    CONSTRAINT purchase_documents_byte_size_check CHECK ((byte_size > 0)),
    CONSTRAINT purchase_documents_document_kind_check CHECK ((document_kind = ANY (ARRAY['purchase'::text, 'sales'::text]))),
    CONSTRAINT purchase_documents_mime_type_check CHECK ((mime_type = ANY (ARRAY['image/png'::text, 'image/jpeg'::text, 'application/pdf'::text]))),
    CONSTRAINT purchase_documents_status_check CHECK ((status = ANY (ARRAY['uploaded'::text, 'upload_failed'::text, 'extracted'::text, 'extraction_failed'::text, 'approved'::text])))
);


--
-- Name: purchase_documents_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.purchase_documents ALTER COLUMN id ADD GENERATED BY DEFAULT AS IDENTITY (
    SEQUENCE NAME public.purchase_documents_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: reassignment_reason_codes; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.reassignment_reason_codes (
    code character varying(50) NOT NULL,
    description text NOT NULL,
    active boolean DEFAULT true
);


--
-- Name: receipt_counters; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.receipt_counters (
    prefix text NOT NULL,
    business_date date NOT NULL,
    next integer DEFAULT 1 NOT NULL,
    CONSTRAINT receipt_counters_next_check CHECK ((next > 0))
);


--
-- Name: reconciliation_flags; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.reconciliation_flags (
    id bigint NOT NULL,
    run_id bigint NOT NULL,
    kind text NOT NULL,
    severity text NOT NULL,
    product_id integer,
    lot_id integer,
    transaction_id integer,
    expected_lb numeric(14,4),
    actual_lb numeric(14,4),
    difference_lb numeric(14,4),
    tolerance_lb numeric(14,4),
    detail jsonb DEFAULT '{}'::jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    CONSTRAINT reconciliation_flags_detail_check CHECK ((jsonb_typeof(detail) = 'object'::text)),
    CONSTRAINT reconciliation_flags_kind_check CHECK ((btrim(kind) <> ''::text)),
    CONSTRAINT reconciliation_flags_severity_check CHECK ((severity = ANY (ARRAY['alarm'::text, 'review'::text, 'yield'::text, 'info'::text])))
);


--
-- Name: reconciliation_flags_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.reconciliation_flags ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.reconciliation_flags_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: reconciliation_runs; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.reconciliation_runs (
    id bigint NOT NULL,
    started_at timestamp with time zone NOT NULL,
    finished_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    plant_date date NOT NULL,
    previous_run_id bigint,
    window_start timestamp with time zone,
    window_end timestamp with time zone,
    job_status text NOT NULL,
    job_error text,
    result text,
    balance_checked boolean DEFAULT false NOT NULL,
    entries_checked integer DEFAULT 0 NOT NULL,
    makes_checked integer DEFAULT 0 NOT NULL,
    lots_checked integer DEFAULT 0 NOT NULL,
    flag_count integer DEFAULT 0 NOT NULL,
    attention_count integer DEFAULT 0 NOT NULL,
    email_status text NOT NULL,
    email_to text,
    email_sent_at timestamp with time zone,
    email_error text,
    email_provider_id text,
    summary jsonb DEFAULT '{}'::jsonb NOT NULL,
    CONSTRAINT reconciliation_runs_attention_count_check CHECK ((attention_count >= 0)),
    CONSTRAINT reconciliation_runs_email_status_check CHECK ((email_status = ANY (ARRAY['sent'::text, 'failed'::text, 'disabled'::text, 'already_sent'::text, 'not_attempted'::text]))),
    CONSTRAINT reconciliation_runs_entries_checked_check CHECK ((entries_checked >= 0)),
    CONSTRAINT reconciliation_runs_flag_count_check CHECK ((flag_count >= 0)),
    CONSTRAINT reconciliation_runs_job_status_check CHECK ((job_status = ANY (ARRAY['completed'::text, 'failed'::text]))),
    CONSTRAINT reconciliation_runs_lots_checked_check CHECK ((lots_checked >= 0)),
    CONSTRAINT reconciliation_runs_makes_checked_check CHECK ((makes_checked >= 0)),
    CONSTRAINT reconciliation_runs_result_check CHECK ((result = ANY (ARRAY['all_clear'::text, 'attention'::text]))),
    CONSTRAINT reconciliation_runs_result_matches_job CHECK (((job_status = 'completed'::text) = (result IS NOT NULL))),
    CONSTRAINT reconciliation_runs_summary_check CHECK ((jsonb_typeof(summary) = 'object'::text))
);


--
-- Name: reconciliation_runs_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.reconciliation_runs ALTER COLUMN id ADD GENERATED BY DEFAULT AS IDENTITY (
    SEQUENCE NAME public.reconciliation_runs_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: run_coverage; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.run_coverage (
    id integer NOT NULL,
    run_id integer NOT NULL,
    sales_order_line_id integer NOT NULL,
    qty_lb numeric(14,4) NOT NULL,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    created_by text,
    CONSTRAINT run_coverage_qty_lb_check CHECK ((qty_lb > (0)::numeric))
);


--
-- Name: run_coverage_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.run_coverage_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: run_coverage_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.run_coverage_id_seq OWNED BY public.run_coverage.id;


--
-- Name: sales_order_allocation_reactivations; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.sales_order_allocation_reactivations (
    transaction_id integer NOT NULL,
    sales_order_line_id integer NOT NULL,
    quantity_lb numeric(14,4) NOT NULL,
    correction_id uuid NOT NULL,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    CONSTRAINT soar_quantity_lb_check CHECK ((quantity_lb >= (0)::numeric))
);


--
-- Name: sales_order_allocations; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.sales_order_allocations (
    id bigint NOT NULL,
    sales_order_id integer NOT NULL,
    sales_order_line_id integer NOT NULL,
    product_id integer NOT NULL,
    lot_id integer,
    quantity_lb numeric(14,4) NOT NULL,
    status text DEFAULT 'active'::text NOT NULL,
    source text NOT NULL,
    ship_transaction_id integer,
    last_ship_transaction_id integer,
    split_from_id bigint,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    created_at_source text DEFAULT 'database'::text NOT NULL,
    created_by text,
    released_at timestamp with time zone,
    released_by text,
    release_reason text,
    expires_at timestamp with time zone,
    note text,
    CONSTRAINT allocations_released_has_time CHECK (((status <> 'released'::text) OR (released_at IS NOT NULL))),
    CONSTRAINT allocations_shipped_has_txn CHECK (((status = 'shipped'::text) = (ship_transaction_id IS NOT NULL))),
    CONSTRAINT soa_quantity_lb_check CHECK ((quantity_lb > (0)::numeric)),
    CONSTRAINT soa_source_check CHECK ((source = ANY (ARRAY['manual'::text, 'auto_fifo'::text, 'staged_lot'::text]))),
    CONSTRAINT soa_status_check CHECK ((status = ANY (ARRAY['active'::text, 'released'::text, 'shipped'::text, 'superseded'::text])))
);


--
-- Name: sales_order_allocations_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.sales_order_allocations ALTER COLUMN id ADD GENERATED BY DEFAULT AS IDENTITY (
    SEQUENCE NAME public.sales_order_allocations_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: sales_order_create_receipts; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.sales_order_create_receipts (
    customer_id integer NOT NULL,
    external_order_reference text NOT NULL,
    order_id integer NOT NULL,
    request_hash text NOT NULL,
    response jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    CONSTRAINT sales_order_create_receipts_external_order_reference_check CHECK ((btrim(external_order_reference) <> ''::text)),
    CONSTRAINT sales_order_create_receipts_reference_trimmed_check CHECK ((external_order_reference = btrim(external_order_reference))),
    CONSTRAINT sales_order_create_receipts_request_hash_check CHECK ((length(request_hash) = 64))
);


--
-- Name: sales_order_flags; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.sales_order_flags (
    so_number text NOT NULL,
    ready boolean DEFAULT false NOT NULL,
    ready_at timestamp with time zone,
    ready_by text DEFAULT 'floor'::text,
    note text,
    updated_at timestamp with time zone DEFAULT now()
);


--
-- Name: sales_order_lines_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.sales_order_lines_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: sales_order_lines_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.sales_order_lines_id_seq OWNED BY public.sales_order_lines.id;


--
-- Name: sales_order_number_counters; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.sales_order_number_counters (
    order_day date NOT NULL,
    last_number bigint NOT NULL,
    CONSTRAINT sales_order_number_counters_last_number_check CHECK ((last_number > 0))
);


--
-- Name: sales_order_shipments; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.sales_order_shipments (
    id integer NOT NULL,
    sales_order_line_id integer NOT NULL,
    transaction_id integer NOT NULL,
    quantity_lb numeric(12,2) NOT NULL,
    shipped_at timestamp with time zone DEFAULT now(),
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    created_at_source text DEFAULT 'database'::text NOT NULL,
    CONSTRAINT sales_order_shipments_quantity_lb_check CHECK ((quantity_lb > (0)::numeric))
);


--
-- Name: sales_order_shipments_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.sales_order_shipments_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: sales_order_shipments_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.sales_order_shipments_id_seq OWNED BY public.sales_order_shipments.id;


--
-- Name: sales_orders_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.sales_orders_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: sales_orders_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.sales_orders_id_seq OWNED BY public.sales_orders.id;


--
-- Name: scheduling_config; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.scheduling_config (
    key text NOT NULL,
    value jsonb NOT NULL,
    description text
);


--
-- Name: search_aliases; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.search_aliases (
    id bigint NOT NULL,
    kind text NOT NULL,
    alias text NOT NULL,
    alias_norm text GENERATED ALWAYS AS (lower(btrim(regexp_replace(alias, '\s+'::text, ' '::text, 'g'::text)))) STORED,
    expansion text,
    product_id integer,
    customer_id integer,
    supplier_id integer,
    language text DEFAULT 'any'::text NOT NULL,
    active boolean DEFAULT true NOT NULL,
    created_by integer,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    deactivated_by integer,
    deactivated_at timestamp with time zone,
    CONSTRAINT search_aliases_alias_check CHECK ((btrim(alias) <> ''::text)),
    CONSTRAINT search_aliases_kind_check CHECK ((kind = ANY (ARRAY['token'::text, 'product'::text, 'customer'::text, 'supplier'::text]))),
    CONSTRAINT search_aliases_language_check CHECK ((language = ANY (ARRAY['any'::text, 'en'::text, 'es'::text]))),
    CONSTRAINT search_aliases_normalized_nonblank CHECK ((alias_norm <> ''::text)),
    CONSTRAINT search_aliases_target_check CHECK ((((kind = 'token'::text) AND (expansion IS NOT NULL) AND (btrim(regexp_replace(expansion, '\s+'::text, ' '::text, 'g'::text)) <> ''::text) AND (product_id IS NULL) AND (customer_id IS NULL) AND (supplier_id IS NULL)) OR ((kind = 'product'::text) AND (product_id IS NOT NULL) AND (expansion IS NULL) AND (customer_id IS NULL) AND (supplier_id IS NULL)) OR ((kind = 'customer'::text) AND (customer_id IS NOT NULL) AND (expansion IS NULL) AND (product_id IS NULL) AND (supplier_id IS NULL)) OR ((kind = 'supplier'::text) AND (supplier_id IS NOT NULL) AND (expansion IS NULL) AND (product_id IS NULL) AND (customer_id IS NULL))))
);


--
-- Name: search_aliases_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.search_aliases ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.search_aliases_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: shift_confirmations; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.shift_confirmations (
    id bigint NOT NULL,
    business_date date NOT NULL,
    actor_id integer NOT NULL,
    outcome text NOT NULL,
    notes text DEFAULT ''::text NOT NULL,
    receipts_seen integer NOT NULL,
    summary_hash text NOT NULL,
    summary_snapshot jsonb NOT NULL,
    exception_id bigint,
    confirmed_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    identity_via text,
    trusted_browser_id bigint,
    CONSTRAINT shift_confirmations_check CHECK (((outcome <> 'discrepancy'::text) OR (btrim(notes) <> ''::text))),
    CONSTRAINT shift_confirmations_identity_via_check CHECK (((identity_via IS NULL) OR (identity_via = 'selection'::text))),
    CONSTRAINT shift_confirmations_outcome_check CHECK ((outcome = ANY (ARRAY['match'::text, 'discrepancy'::text]))),
    CONSTRAINT shift_confirmations_receipts_seen_check CHECK ((receipts_seen >= 0)),
    CONSTRAINT shift_confirmations_summary_hash_check CHECK ((length(summary_hash) = 64)),
    CONSTRAINT shift_confirmations_summary_snapshot_check CHECK ((jsonb_typeof(summary_snapshot) = 'array'::text))
);


--
-- Name: shift_confirmations_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.shift_confirmations ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.shift_confirmations_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: ship_order_commit_receipts; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.ship_order_commit_receipts (
    id bigint NOT NULL,
    sales_order_id integer NOT NULL,
    request_hash text NOT NULL,
    shipment_id integer NOT NULL,
    response_json jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    CONSTRAINT ship_order_commit_receipts_request_hash_check CHECK ((length(request_hash) = 64))
);


--
-- Name: ship_order_commit_receipts_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.ship_order_commit_receipts_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: ship_order_commit_receipts_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.ship_order_commit_receipts_id_seq OWNED BY public.ship_order_commit_receipts.id;


--
-- Name: shipment_lines; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.shipment_lines (
    id integer NOT NULL,
    shipment_id integer NOT NULL,
    transaction_id integer NOT NULL,
    sales_order_line_id integer,
    product_id integer NOT NULL,
    quantity_lb numeric NOT NULL,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    created_at_source text DEFAULT 'database'::text NOT NULL
);


--
-- Name: shipment_lines_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.shipment_lines_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: shipment_lines_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.shipment_lines_id_seq OWNED BY public.shipment_lines.id;


--
-- Name: shipments; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.shipments (
    id integer NOT NULL,
    sales_order_id integer,
    customer_id integer,
    shipped_at timestamp with time zone NOT NULL,
    transaction_id integer,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    created_at_source text DEFAULT 'database'::text NOT NULL,
    bol_reference text,
    proof_status text,
    proof_due_at timestamp with time zone,
    ticket_id bigint,
    entered_by_actor_id integer,
    client_source text,
    CONSTRAINT shipments_proof_status_check CHECK ((proof_status = ANY (ARRAY['complete'::text, 'photo_pending'::text])))
);


--
-- Name: shipments_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.shipments_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: shipments_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.shipments_id_seq OWNED BY public.shipments.id;


--
-- Name: shortage_evidence_claims; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.shortage_evidence_claims (
    id bigint NOT NULL,
    exception_id bigint NOT NULL,
    shortage_flag_id bigint,
    evidence_ticket_id bigint NOT NULL,
    evidence_receipt_number text NOT NULL,
    lot_id integer NOT NULL,
    claimed_lb numeric(14,4) NOT NULL,
    claimed_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    claimed_by_actor_id integer,
    CONSTRAINT shortage_evidence_claims_claimed_lb_check CHECK ((claimed_lb > (0)::numeric))
);


--
-- Name: shortage_evidence_claims_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.shortage_evidence_claims ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.shortage_evidence_claims_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: shortage_flags; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.shortage_flags (
    id bigint NOT NULL,
    transaction_id integer NOT NULL,
    product_id integer NOT NULL,
    lot_id integer NOT NULL,
    short_lb numeric(14,4) NOT NULL,
    exception_id bigint,
    opened_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    due_at timestamp with time zone NOT NULL,
    owner_actor_id integer,
    status text DEFAULT 'open'::text NOT NULL,
    resolution_kind text,
    resolution_ticket_id bigint,
    resolved_at timestamp with time zone,
    resolved_by_actor_id integer,
    CONSTRAINT shortage_flags_closed_needs_time CHECK (((status <> ALL (ARRAY['resolved'::text, 'waived'::text])) OR (resolved_at IS NOT NULL))),
    CONSTRAINT shortage_flags_resolution_kind_check CHECK ((resolution_kind = ANY (ARRAY['counted'::text, 'missing_movement'::text, 'voided'::text, 'unverified'::text]))),
    CONSTRAINT shortage_flags_resolved_needs_kind CHECK (((status = 'resolved'::text) = (resolution_kind IS NOT NULL))),
    CONSTRAINT shortage_flags_short_lb_check CHECK ((short_lb > (0)::numeric)),
    CONSTRAINT shortage_flags_status_check CHECK ((status = ANY (ARRAY['open'::text, 'resolved'::text, 'waived'::text, 'escalated'::text])))
);


--
-- Name: shortage_flags_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.shortage_flags ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.shortage_flags_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: supplier_product_aliases; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.supplier_product_aliases (
    id integer NOT NULL,
    supplier_id integer NOT NULL,
    vendor_description text NOT NULL,
    product_id integer NOT NULL,
    lb_per_unit numeric(14,4),
    unit text,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    created_by text,
    updated_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    CONSTRAINT supplier_product_aliases_lb_per_unit_check CHECK ((lb_per_unit > (0)::numeric))
);


--
-- Name: supplier_product_aliases_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.supplier_product_aliases ALTER COLUMN id ADD GENERATED BY DEFAULT AS IDENTITY (
    SEQUENCE NAME public.supplier_product_aliases_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: suppliers; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.suppliers (
    id integer NOT NULL,
    name text NOT NULL,
    active boolean DEFAULT true NOT NULL,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    short_code text,
    CONSTRAINT suppliers_short_code_check CHECK ((short_code ~ '^[A-Z]{4}$'::text))
);


--
-- Name: suppliers_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.suppliers ALTER COLUMN id ADD GENERATED BY DEFAULT AS IDENTITY (
    SEQUENCE NAME public.suppliers_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: supply_requests; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.supply_requests (
    id integer NOT NULL,
    product_id integer,
    item_text text,
    qty numeric,
    note text,
    requested_by text NOT NULL,
    status text DEFAULT 'open'::text NOT NULL,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    done_at timestamp with time zone,
    CONSTRAINT supply_requests_done_at_check CHECK (((status = 'done'::text) = (done_at IS NOT NULL))),
    CONSTRAINT supply_requests_item_text_nonblank_check CHECK (((item_text IS NULL) OR (btrim(item_text) <> ''::text))),
    CONSTRAINT supply_requests_qty_check CHECK (((qty IS NULL) OR (qty > (0)::numeric))),
    CONSTRAINT supply_requests_status_check CHECK ((status = ANY (ARRAY['open'::text, 'done'::text]))),
    CONSTRAINT supply_requests_target_xor_check CHECK (((product_id IS NULL) <> (item_text IS NULL)))
);


--
-- Name: supply_requests_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.supply_requests ALTER COLUMN id ADD GENERATED BY DEFAULT AS IDENTITY (
    SEQUENCE NAME public.supply_requests_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: ticket_attestations; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.ticket_attestations (
    ticket_id bigint NOT NULL,
    kind text NOT NULL,
    actor_id integer NOT NULL,
    attested_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    CONSTRAINT ticket_attestations_kind_check CHECK ((kind = 'kosher_procedure'::text))
);


--
-- Name: todays_transactions; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.todays_transactions AS
 SELECT t.id,
    t.type,
    t."timestamp",
    t.notes,
    p.name AS product,
    l.lot_code,
    (tl.quantity_lb)::numeric(14,4) AS quantity_lb
   FROM (((public.ledger_current_transactions t
     JOIN public.ledger_current_transaction_lines tl ON ((tl.transaction_id = t.id)))
     JOIN public.lots l ON ((l.id = tl.lot_id)))
     JOIN public.products p ON ((p.id = tl.product_id)))
  WHERE ((t.effective_status = 'posted'::text) AND (t.business_date = ((now() AT TIME ZONE 'America/New_York'::text))::date))
  ORDER BY t."timestamp" DESC;


--
-- Name: trace_event_lots; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.trace_event_lots (
    id bigint NOT NULL,
    trace_event_id bigint NOT NULL,
    lot_id integer NOT NULL,
    role text NOT NULL,
    quantity_lb numeric(14,4) NOT NULL,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    created_at_source text DEFAULT 'database'::text NOT NULL,
    CONSTRAINT tel_role_sign CHECK ((((role = ANY (ARRAY['output'::text, 'received'::text])) AND (quantity_lb > (0)::numeric)) OR ((role = ANY (ARRAY['input'::text, 'shipped'::text])) AND (quantity_lb < (0)::numeric)) OR (role = ANY (ARRAY['adjusted'::text, 'moved'::text])))),
    CONSTRAINT trace_event_lots_quantity_lb_check CHECK ((quantity_lb <> (0)::numeric)),
    CONSTRAINT trace_event_lots_role_check CHECK ((role = ANY (ARRAY['input'::text, 'output'::text, 'shipped'::text, 'received'::text, 'adjusted'::text, 'moved'::text])))
);


--
-- Name: trace_event_lots_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.trace_event_lots ALTER COLUMN id ADD GENERATED BY DEFAULT AS IDENTITY (
    SEQUENCE NAME public.trace_event_lots_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: trace_events; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.trace_events (
    id bigint NOT NULL,
    event_uuid uuid DEFAULT gen_random_uuid() NOT NULL,
    event_type text NOT NULL,
    epcis_type text NOT NULL,
    transaction_id integer NOT NULL,
    correction_id uuid,
    occurred_at timestamp with time zone NOT NULL,
    recorded_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    business_date date NOT NULL,
    late_recorded boolean GENERATED ALWAYS AS (((recorded_at - occurred_at) > '24:00:00'::interval)) STORED,
    biz_location text DEFAULT 'seven-wells-plant'::text NOT NULL,
    source_party text,
    destination_party text,
    customer_id integer,
    sales_order_id integer,
    operator_id text,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    created_at_source text DEFAULT 'database'::text NOT NULL,
    CONSTRAINT trace_events_correction_pairing CHECK (((event_type = ANY (ARRAY['void'::text, 'restore'::text, 'amend'::text])) = (correction_id IS NOT NULL))),
    CONSTRAINT trace_events_epcis_type_check CHECK ((epcis_type = ANY (ARRAY['object'::text, 'transformation'::text, 'aggregation'::text]))),
    CONSTRAINT trace_events_event_type_check CHECK ((event_type = ANY (ARRAY['receive'::text, 'make'::text, 'pack'::text, 'ship'::text, 'adjust'::text, 'void'::text, 'restore'::text, 'amend'::text, 'merge'::text])))
);


--
-- Name: trace_events_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.trace_events ALTER COLUMN id ADD GENERATED BY DEFAULT AS IDENTITY (
    SEQUENCE NAME public.trace_events_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: transaction_lines_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.transaction_lines_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: transaction_lines_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.transaction_lines_id_seq OWNED BY public.transaction_lines.id;


--
-- Name: transaction_lot_confirmations; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.transaction_lot_confirmations (
    transaction_id integer NOT NULL,
    lot_id integer NOT NULL,
    method text NOT NULL,
    value text NOT NULL,
    actor_id integer,
    move_id bigint,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    CONSTRAINT transaction_lot_confirmations_check CHECK (((method = 'pallet'::text) = (move_id IS NOT NULL))),
    CONSTRAINT transaction_lot_confirmations_method_check CHECK ((method = ANY (ARRAY['last4'::text, 'full_code'::text, 'scan'::text, 'pallet'::text, 'selected'::text]))),
    CONSTRAINT transaction_lot_confirmations_value_check CHECK ((btrim(value) <> ''::text))
);


--
-- Name: transaction_substitutions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.transaction_substitutions (
    transaction_id integer NOT NULL,
    ingredient_product_id integer NOT NULL,
    substitute_product_id integer,
    lot_id integer,
    reason_code text NOT NULL,
    note text,
    actor_id integer,
    created_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    CONSTRAINT transaction_substitutions_check CHECK (((substitute_product_id IS NULL) = (lot_id IS NULL))),
    CONSTRAINT transaction_substitutions_check1 CHECK ((substitute_product_id IS DISTINCT FROM ingredient_product_id)),
    CONSTRAINT transaction_substitutions_reason_code_check CHECK ((btrim(reason_code) <> ''::text))
);


--
-- Name: transactions_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

CREATE SEQUENCE public.transactions_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


--
-- Name: transactions_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: -
--

ALTER SEQUENCE public.transactions_id_seq OWNED BY public.transactions.id;


--
-- Name: trusted_browser_attempts; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.trusted_browser_attempts (
    id bigint NOT NULL,
    kind text NOT NULL,
    ok boolean NOT NULL,
    attempted_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    CONSTRAINT trusted_browser_attempts_kind_check CHECK ((kind = ANY (ARRAY['request'::text, 'approve'::text])))
);


--
-- Name: trusted_browser_attempts_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.trusted_browser_attempts ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.trusted_browser_attempts_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: trusted_browser_audit; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.trusted_browser_audit (
    id bigint NOT NULL,
    browser_id bigint NOT NULL,
    action text NOT NULL,
    by_actor_id integer NOT NULL,
    at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    CONSTRAINT trusted_browser_audit_action_check CHECK ((action = ANY (ARRAY['approve'::text, 'revoke'::text])))
);


--
-- Name: trusted_browser_audit_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.trusted_browser_audit ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.trusted_browser_audit_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: trusted_browsers; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.trusted_browsers (
    id bigint NOT NULL,
    secret_hash text NOT NULL,
    status text DEFAULT 'pending'::text NOT NULL,
    pairing_code_hash text,
    pairing_expires_at timestamp with time zone,
    label text,
    requested_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    approved_at timestamp with time zone,
    approved_by_actor_id integer,
    revoked_at timestamp with time zone,
    revoked_by_actor_id integer,
    revoked_reason text,
    last_seen_at timestamp with time zone,
    CONSTRAINT trusted_browsers_check CHECK (((status = 'approved'::text) = ((approved_at IS NOT NULL) AND (revoked_at IS NULL)))),
    CONSTRAINT trusted_browsers_check1 CHECK (((status = 'approved'::text) <= ((approved_by_actor_id IS NOT NULL) AND (label IS NOT NULL)))),
    CONSTRAINT trusted_browsers_check2 CHECK (((status = 'pending'::text) = (pairing_code_hash IS NOT NULL))),
    CONSTRAINT trusted_browsers_check3 CHECK (((revoked_at IS NULL) = (revoked_reason IS NULL))),
    CONSTRAINT trusted_browsers_label_check CHECK (((label IS NULL) OR ((char_length(label) >= 1) AND (char_length(label) <= 60)))),
    CONSTRAINT trusted_browsers_pairing_code_hash_check CHECK (((pairing_code_hash IS NULL) OR (length(pairing_code_hash) = 64))),
    CONSTRAINT trusted_browsers_revoked_reason_check CHECK (((revoked_reason IS NULL) OR (revoked_reason = ANY (ARRAY['owner'::text, 'expired'::text])))),
    CONSTRAINT trusted_browsers_secret_hash_check CHECK ((length(secret_hash) = 64)),
    CONSTRAINT trusted_browsers_status_check CHECK ((status = ANY (ARRAY['pending'::text, 'approved'::text, 'revoked'::text, 'expired'::text])))
);


--
-- Name: trusted_browsers_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.trusted_browsers ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.trusted_browsers_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: v_batch_ingredients; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.v_batch_ingredients AS
 SELECT b.id AS batch_id,
    b.name AS batch_name,
    b.odoo_code AS batch_ref,
    b.default_batch_lb AS batch_weight,
    i.id AS ingredient_id,
    i.name AS ingredient_name,
    i.odoo_code AS ingredient_ref,
    bf.quantity_lb
   FROM ((public.products b
     JOIN public.batch_formulas bf ON ((bf.product_id = b.id)))
     JOIN public.products i ON ((i.id = bf.ingredient_product_id)))
  WHERE (b.type = 'batch'::text)
  ORDER BY b.name, i.name;


--
-- Name: v_batch_products_needing_setup; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.v_batch_products_needing_setup AS
 SELECT p.id AS product_id,
    p.name AS product_name,
    p.product_category,
    p.production_context,
    p.verification_status,
    COALESCE(p.has_bom, false) AS has_bom,
    p.bom_status,
    p.customer_name,
    p.created_via,
    count(DISTINCT
        CASE
            WHEN (t.type = 'production'::text) THEN t.id
            ELSE NULL::integer
        END) AS batch_count,
    COALESCE(sum(
        CASE
            WHEN ((t.type = 'production'::text) AND (tl.quantity_lb > (0)::numeric)) THEN tl.quantity_lb
            ELSE (0)::numeric
        END), (0)::numeric) AS total_produced
   FROM (((public.products p
     LEFT JOIN public.lots l ON ((l.product_id = p.id)))
     LEFT JOIN ( SELECT cl.id,
            cl.transaction_id,
            cl.product_id,
            cl.lot_id,
            cl.quantity_lb,
            cl.created_at,
            cl.created_at_source,
            cl.latest_correction_id,
            cl.latest_correction_created_at,
            cl.latest_correction_operator_id,
            cl.effective_record
           FROM (public.ledger_current_transaction_lines cl
             JOIN public.ledger_current_transactions ct ON ((ct.id = cl.transaction_id)))
          WHERE (ct.effective_status = 'posted'::text)) tl ON ((tl.lot_id = l.id)))
     LEFT JOIN public.ledger_current_transactions t ON ((t.id = tl.transaction_id)))
  WHERE ((p.type = 'finished_good'::text) AND ((p.verification_status)::text = ANY (ARRAY[('unverified'::character varying)::text, ('incomplete'::character varying)::text])) AND (COALESCE(p.active, true) = true))
  GROUP BY p.id, p.name, p.product_category, p.production_context, p.verification_status, p.has_bom, p.bom_status, p.customer_name, p.created_via
  ORDER BY (count(DISTINCT
        CASE
            WHEN (t.type = 'production'::text) THEN t.id
            ELSE NULL::integer
        END)) DESC;


--
-- Name: v_batch_summary; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.v_batch_summary AS
 SELECT id,
    name,
    odoo_code AS internal_ref,
    default_batch_lb AS batch_weight,
    yield_25lb_cases,
    yield_10lb_cases,
    yield_retail_cases,
    yield_retail_bags,
    retail_bag_oz,
    bags_per_case,
    brand,
    active
   FROM public.products p
  WHERE (type = 'batch'::text)
  ORDER BY odoo_code;


--
-- Name: v_finished_product_bom; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.v_finished_product_bom AS
 SELECT fp.id AS finished_product_id,
    fp.name AS finished_product_name,
    fp.odoo_code AS finished_ref,
    cp.id AS component_id,
    cp.name AS component_name,
    cp.odoo_code AS component_ref,
    cp.type AS component_type,
    pb.quantity,
    pb.uom
   FROM ((public.products fp
     JOIN public.product_bom pb ON ((pb.finished_product_id = fp.id)))
     JOIN public.products cp ON ((cp.id = pb.component_product_id)))
  WHERE (fp.type = 'finished'::text)
  ORDER BY fp.name, cp.type, cp.name;


--
-- Name: v_lot_quantities; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.v_lot_quantities AS
 SELECT l.id AS lot_id,
    l.lot_code,
    l.product_id,
    p.name AS product_name,
    COALESCE(sum(tl.quantity_lb), (0)::numeric) AS quantity_on_hand,
    COALESCE(p.uom, 'lb'::text) AS uom
   FROM ((public.lots l
     JOIN public.products p ON ((p.id = l.product_id)))
     LEFT JOIN ( SELECT cl.id,
            cl.transaction_id,
            cl.product_id,
            cl.lot_id,
            cl.quantity_lb,
            cl.created_at,
            cl.created_at_source,
            cl.latest_correction_id,
            cl.latest_correction_created_at,
            cl.latest_correction_operator_id,
            cl.effective_record
           FROM (public.ledger_current_transaction_lines cl
             JOIN public.ledger_current_transactions ct ON ((ct.id = cl.transaction_id)))
          WHERE (ct.effective_status = 'posted'::text)) tl ON ((tl.lot_id = l.id)))
  GROUP BY l.id, l.lot_code, l.product_id, p.name, p.uom;


--
-- Name: v_products_missing_boms; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.v_products_missing_boms AS
 SELECT p.id AS product_id,
    p.name AS product_name,
    p.product_category,
    p.production_context,
    p.verification_status,
    p.customer_name,
    count(DISTINCT
        CASE
            WHEN (t.type = 'production'::text) THEN t.id
            ELSE NULL::integer
        END) AS batch_count,
    COALESCE(sum(
        CASE
            WHEN ((t.type = 'production'::text) AND (tl.quantity_lb > (0)::numeric)) THEN tl.quantity_lb
            ELSE (0)::numeric
        END), (0)::numeric) AS total_produced,
    max(
        CASE
            WHEN (t.type = 'production'::text) THEN t."timestamp"
            ELSE NULL::timestamp without time zone
        END) AS last_produced
   FROM (((public.products p
     LEFT JOIN public.lots l ON ((l.product_id = p.id)))
     LEFT JOIN ( SELECT cl.id,
            cl.transaction_id,
            cl.product_id,
            cl.lot_id,
            cl.quantity_lb,
            cl.created_at,
            cl.created_at_source,
            cl.latest_correction_id,
            cl.latest_correction_created_at,
            cl.latest_correction_operator_id,
            cl.effective_record
           FROM (public.ledger_current_transaction_lines cl
             JOIN public.ledger_current_transactions ct ON ((ct.id = cl.transaction_id)))
          WHERE (ct.effective_status = 'posted'::text)) tl ON ((tl.lot_id = l.id)))
     LEFT JOIN public.ledger_current_transactions t ON ((t.id = tl.transaction_id)))
  WHERE ((p.type = 'finished_good'::text) AND ((COALESCE(p.has_bom, false) = false) OR ((p.bom_status)::text = 'none'::text)) AND (COALESCE(p.active, true) = true) AND ((COALESCE(p.production_context, 'standard'::character varying))::text = 'standard'::text))
  GROUP BY p.id, p.name, p.product_category, p.production_context, p.verification_status, p.customer_name
 HAVING (count(DISTINCT
        CASE
            WHEN (t.type = 'production'::text) THEN t.id
            ELSE NULL::integer
        END) >= 1)
  ORDER BY (count(DISTINCT
        CASE
            WHEN (t.type = 'production'::text) THEN t.id
            ELSE NULL::integer
        END)) DESC;


--
-- Name: v_recent_lot_reassignments; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.v_recent_lot_reassignments AS
 SELECT lr.id,
    lr.lot_code,
    lr.from_product_name,
    lr.to_product_name,
    lr.quantity_affected,
    lr.uom,
    lr.reason_code,
    rc.description AS reason_description,
    lr.reason_notes,
    lr.reassigned_by,
    lr.reassigned_at
   FROM (public.lot_reassignments lr
     LEFT JOIN public.reassignment_reason_codes rc ON (((rc.code)::text = (lr.reason_code)::text)))
  ORDER BY lr.reassigned_at DESC;


--
-- Name: v_test_batches_for_review; Type: VIEW; Schema: public; Owner: -
--

CREATE VIEW public.v_test_batches_for_review AS
 SELECT p.id AS product_id,
    p.name AS product_name,
    p.product_category,
    p.production_context,
    p.customer_name,
    count(DISTINCT
        CASE
            WHEN (t.type = 'production'::text) THEN t.id
            ELSE NULL::integer
        END) AS batch_count,
    COALESCE(sum(
        CASE
            WHEN ((t.type = 'production'::text) AND (tl.quantity_lb > (0)::numeric)) THEN tl.quantity_lb
            ELSE (0)::numeric
        END), (0)::numeric) AS total_produced,
    max(
        CASE
            WHEN (t.type = 'production'::text) THEN t."timestamp"
            ELSE NULL::timestamp without time zone
        END) AS last_produced,
        CASE
            WHEN (count(DISTINCT
            CASE
                WHEN (t.type = 'production'::text) THEN t.id
                ELSE NULL::integer
            END) >= 3) THEN 'Consider promoting to standard'::text
            WHEN (count(DISTINCT
            CASE
                WHEN (t.type = 'production'::text) THEN t.id
                ELSE NULL::integer
            END) >= 1) THEN 'In testing'::text
            ELSE 'No batches yet'::text
        END AS recommendation
   FROM (((public.products p
     LEFT JOIN public.lots l ON ((l.product_id = p.id)))
     LEFT JOIN ( SELECT cl.id,
            cl.transaction_id,
            cl.product_id,
            cl.lot_id,
            cl.quantity_lb,
            cl.created_at,
            cl.created_at_source,
            cl.latest_correction_id,
            cl.latest_correction_created_at,
            cl.latest_correction_operator_id,
            cl.effective_record
           FROM (public.ledger_current_transaction_lines cl
             JOIN public.ledger_current_transactions ct ON ((ct.id = cl.transaction_id)))
          WHERE (ct.effective_status = 'posted'::text)) tl ON ((tl.lot_id = l.id)))
     LEFT JOIN public.ledger_current_transactions t ON ((t.id = tl.transaction_id)))
  WHERE (((p.production_context)::text = ANY (ARRAY[('test_batch'::character varying)::text, ('sample'::character varying)::text, ('one_off'::character varying)::text])) AND (COALESCE(p.active, true) = true))
  GROUP BY p.id, p.name, p.product_category, p.production_context, p.customer_name
  ORDER BY (count(DISTINCT
        CASE
            WHEN (t.type = 'production'::text) THEN t.id
            ELSE NULL::integer
        END)) DESC;


--
-- Name: write_tickets; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.write_tickets (
    id bigint NOT NULL,
    ticket_hash text NOT NULL,
    action text NOT NULL,
    actor_id integer,
    operator_id text NOT NULL,
    key_kind text NOT NULL,
    client_source text NOT NULL,
    payload jsonb NOT NULL,
    payload_hash text NOT NULL,
    state_hash text NOT NULL,
    draft jsonb NOT NULL,
    warnings jsonb DEFAULT '[]'::jsonb NOT NULL,
    status text DEFAULT 'prepared'::text NOT NULL,
    prepared_at timestamp with time zone DEFAULT clock_timestamp() NOT NULL,
    expires_at timestamp with time zone NOT NULL,
    committed_at timestamp with time zone,
    receipt_number text,
    result_ref jsonb,
    response jsonb,
    acknowledged jsonb DEFAULT '[]'::jsonb NOT NULL,
    reject_reason text,
    identity_via text,
    trusted_browser_id bigint,
    CONSTRAINT write_tickets_action_check CHECK (((action = ANY (ARRAY['receive'::text, 'make'::text, 'pack'::text, 'adjust'::text, 'found'::text])) OR (action = 'move_lot'::text) OR (action = ANY (ARRAY['create_order'::text, 'add_order_lines'::text, 'update_order_line'::text, 'cancel_order_line'::text, 'update_order_header'::text, 'update_order_status'::text, 'mark_order_ready'::text, 'cancel_order'::text, 'close_order'::text, 'reopen_order'::text])) OR (action = ANY (ARRAY['create_expected_receipt'::text, 'update_expected_receipt'::text, 'cancel_expected_receipt'::text])) OR (action = ANY (ARRAY['ship_order'::text, 'ship_standalone'::text, 'ship_bulk'::text])) OR (action = 'update_supplier_lot'::text) OR (action = ANY (ARRAY['resolve_exception'::text, 'void'::text])) OR (action = 'create_customer'::text))),
    CONSTRAINT write_tickets_check CHECK (((key_kind = 'actor'::text) = (actor_id IS NOT NULL))),
    CONSTRAINT write_tickets_client_source_check CHECK ((client_source = ANY (ARRAY['mcp'::text, 'dashboard'::text, 'fl_assistant'::text, 'api'::text]))),
    CONSTRAINT write_tickets_identity_via_check CHECK (((identity_via IS NULL) OR (identity_via = 'selection'::text))),
    CONSTRAINT write_tickets_key_kind_check CHECK ((key_kind = ANY (ARRAY['actor'::text, 'legacy_ledger'::text, 'legacy_dashboard'::text]))),
    CONSTRAINT write_tickets_payload_hash_check CHECK ((length(payload_hash) = 64)),
    CONSTRAINT write_tickets_state_hash_check CHECK ((length(state_hash) = 64)),
    CONSTRAINT write_tickets_status_check CHECK ((status = ANY (ARRAY['prepared'::text, 'committed'::text, 'expired'::text, 'rejected'::text, 'superseded'::text, 'awaiting_approval'::text]))),
    CONSTRAINT write_tickets_ticket_hash_check CHECK ((length(ticket_hash) = 64))
);


--
-- Name: write_tickets_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.write_tickets ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.write_tickets_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: actors id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.actors ALTER COLUMN id SET DEFAULT nextval('public.actors_id_seq'::regclass);


--
-- Name: allergens id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.allergens ALTER COLUMN id SET DEFAULT nextval('public.allergens_id_seq'::regclass);


--
-- Name: batch_formulas id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.batch_formulas ALTER COLUMN id SET DEFAULT nextval('public.batch_formulas_id_seq'::regclass);


--
-- Name: bom_lines id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.bom_lines ALTER COLUMN id SET DEFAULT nextval('public.bom_lines_id_seq'::regclass);


--
-- Name: boms id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.boms ALTER COLUMN id SET DEFAULT nextval('public.boms_id_seq'::regclass);


--
-- Name: customer_aliases id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.customer_aliases ALTER COLUMN id SET DEFAULT nextval('public.customer_aliases_id_seq'::regclass);


--
-- Name: customers id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.customers ALTER COLUMN id SET DEFAULT nextval('public.customers_id_seq'::regclass);


--
-- Name: ingredient_lot_consumption id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.ingredient_lot_consumption ALTER COLUMN id SET DEFAULT nextval('public.ingredient_lot_consumption_id_seq'::regclass);


--
-- Name: inventory_adjustments id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.inventory_adjustments ALTER COLUMN id SET DEFAULT nextval('public.inventory_adjustments_id_seq'::regclass);


--
-- Name: line_capacity_modes id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.line_capacity_modes ALTER COLUMN id SET DEFAULT nextval('public.line_capacity_modes_id_seq'::regclass);


--
-- Name: lot_reassignments id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.lot_reassignments ALTER COLUMN id SET DEFAULT nextval('public.lot_reassignments_id_seq'::regclass);


--
-- Name: lot_supplier_codes id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.lot_supplier_codes ALTER COLUMN id SET DEFAULT nextval('public.lot_supplier_codes_id_seq'::regclass);


--
-- Name: lots id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.lots ALTER COLUMN id SET DEFAULT nextval('public.lots_id_seq'::regclass);


--
-- Name: notes id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.notes ALTER COLUMN id SET DEFAULT nextval('public.notes_id_seq'::regclass);


--
-- Name: oauth_tokens id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.oauth_tokens ALTER COLUMN id SET DEFAULT nextval('public.oauth_tokens_id_seq'::regclass);


--
-- Name: product_allergens id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.product_allergens ALTER COLUMN id SET DEFAULT nextval('public.product_allergens_id_seq'::regclass);


--
-- Name: product_bom id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.product_bom ALTER COLUMN id SET DEFAULT nextval('public.product_bom_id_seq'::regclass);


--
-- Name: product_line_assignments id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.product_line_assignments ALTER COLUMN id SET DEFAULT nextval('public.product_line_assignments_id_seq'::regclass);


--
-- Name: product_verification_history id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.product_verification_history ALTER COLUMN id SET DEFAULT nextval('public.product_verification_history_id_seq'::regclass);


--
-- Name: production_lines id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.production_lines ALTER COLUMN id SET DEFAULT nextval('public.production_lines_id_seq'::regclass);


--
-- Name: production_runs id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.production_runs ALTER COLUMN id SET DEFAULT nextval('public.production_runs_id_seq'::regclass);


--
-- Name: production_schedule id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.production_schedule ALTER COLUMN id SET DEFAULT nextval('public.production_schedule_id_seq'::regclass);


--
-- Name: products id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.products ALTER COLUMN id SET DEFAULT nextval('public.products_id_seq'::regclass);


--
-- Name: run_coverage id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.run_coverage ALTER COLUMN id SET DEFAULT nextval('public.run_coverage_id_seq'::regclass);


--
-- Name: sales_order_lines id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_order_lines ALTER COLUMN id SET DEFAULT nextval('public.sales_order_lines_id_seq'::regclass);


--
-- Name: sales_order_shipments id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_order_shipments ALTER COLUMN id SET DEFAULT nextval('public.sales_order_shipments_id_seq'::regclass);


--
-- Name: sales_orders id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_orders ALTER COLUMN id SET DEFAULT nextval('public.sales_orders_id_seq'::regclass);


--
-- Name: ship_order_commit_receipts id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.ship_order_commit_receipts ALTER COLUMN id SET DEFAULT nextval('public.ship_order_commit_receipts_id_seq'::regclass);


--
-- Name: shipment_lines id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shipment_lines ALTER COLUMN id SET DEFAULT nextval('public.shipment_lines_id_seq'::regclass);


--
-- Name: shipments id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shipments ALTER COLUMN id SET DEFAULT nextval('public.shipments_id_seq'::regclass);


--
-- Name: transaction_lines id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.transaction_lines ALTER COLUMN id SET DEFAULT nextval('public.transaction_lines_id_seq'::regclass);


--
-- Name: transactions id; Type: DEFAULT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.transactions ALTER COLUMN id SET DEFAULT nextval('public.transactions_id_seq'::regclass);


--
-- Name: actor_write_audit actor_write_audit_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.actor_write_audit
    ADD CONSTRAINT actor_write_audit_pkey PRIMARY KEY (id);


--
-- Name: actors actors_key_hash_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.actors
    ADD CONSTRAINT actors_key_hash_key UNIQUE (key_hash);


--
-- Name: actors actors_name_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.actors
    ADD CONSTRAINT actors_name_key UNIQUE (name);


--
-- Name: actors actors_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.actors
    ADD CONSTRAINT actors_pkey PRIMARY KEY (id);


--
-- Name: adjustment_alerts adjustment_alerts_idempotency_key_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.adjustment_alerts
    ADD CONSTRAINT adjustment_alerts_idempotency_key_key UNIQUE (idempotency_key);


--
-- Name: adjustment_alerts adjustment_alerts_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.adjustment_alerts
    ADD CONSTRAINT adjustment_alerts_pkey PRIMARY KEY (id);


--
-- Name: adjustment_alerts adjustment_alerts_transaction_id_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.adjustment_alerts
    ADD CONSTRAINT adjustment_alerts_transaction_id_key UNIQUE (transaction_id);


--
-- Name: adjustment_reason_codes adjustment_reason_codes_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.adjustment_reason_codes
    ADD CONSTRAINT adjustment_reason_codes_pkey PRIMARY KEY (code);


--
-- Name: allergens allergens_name_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.allergens
    ADD CONSTRAINT allergens_name_key UNIQUE (name);


--
-- Name: allergens allergens_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.allergens
    ADD CONSTRAINT allergens_pkey PRIMARY KEY (id);


--
-- Name: assistant_attachment_links assistant_attachment_links_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assistant_attachment_links
    ADD CONSTRAINT assistant_attachment_links_pkey PRIMARY KEY (session_id, attachment_id);


--
-- Name: assistant_drafts assistant_drafts_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assistant_drafts
    ADD CONSTRAINT assistant_drafts_pkey PRIMARY KEY (id);


--
-- Name: assistant_drafts assistant_drafts_ticket_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assistant_drafts
    ADD CONSTRAINT assistant_drafts_ticket_key UNIQUE (ticket);


--
-- Name: assistant_sessions assistant_sessions_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assistant_sessions
    ADD CONSTRAINT assistant_sessions_pkey PRIMARY KEY (id);


--
-- Name: assistant_turns assistant_turns_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assistant_turns
    ADD CONSTRAINT assistant_turns_pkey PRIMARY KEY (session_id, id);


--
-- Name: assistant_unmatched_words assistant_unmatched_words_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assistant_unmatched_words
    ADD CONSTRAINT assistant_unmatched_words_pkey PRIMARY KEY (id);


--
-- Name: attachments attachments_attachment_ref_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.attachments
    ADD CONSTRAINT attachments_attachment_ref_key UNIQUE (attachment_ref);


--
-- Name: attachments attachments_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.attachments
    ADD CONSTRAINT attachments_pkey PRIMARY KEY (id);


--
-- Name: attachments attachments_storage_path_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.attachments
    ADD CONSTRAINT attachments_storage_path_key UNIQUE (storage_path);


--
-- Name: batch_formulas batch_formulas_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.batch_formulas
    ADD CONSTRAINT batch_formulas_pkey PRIMARY KEY (id);


--
-- Name: bom_lines bom_lines_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.bom_lines
    ADD CONSTRAINT bom_lines_pkey PRIMARY KEY (id);


--
-- Name: boms boms_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.boms
    ADD CONSTRAINT boms_pkey PRIMARY KEY (id);


--
-- Name: certifications certifications_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.certifications
    ADD CONSTRAINT certifications_pkey PRIMARY KEY (id);


--
-- Name: correction_reason_legacy_codes correction_reason_legacy_codes_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.correction_reason_legacy_codes
    ADD CONSTRAINT correction_reason_legacy_codes_pkey PRIMARY KEY (source, legacy_code);


--
-- Name: correction_reasons correction_reasons_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.correction_reasons
    ADD CONSTRAINT correction_reasons_pkey PRIMARY KEY (code);


--
-- Name: customer_aliases customer_aliases_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.customer_aliases
    ADD CONSTRAINT customer_aliases_pkey PRIMARY KEY (id);


--
-- Name: customer_product_aliases customer_product_aliases_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.customer_product_aliases
    ADD CONSTRAINT customer_product_aliases_pkey PRIMARY KEY (id);


--
-- Name: customers customers_name_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.customers
    ADD CONSTRAINT customers_name_key UNIQUE (name);


--
-- Name: customers customers_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.customers
    ADD CONSTRAINT customers_pkey PRIMARY KEY (id);


--
-- Name: exceptions exceptions_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.exceptions
    ADD CONSTRAINT exceptions_pkey PRIMARY KEY (id);


--
-- Name: expected_receipts expected_receipts_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.expected_receipts
    ADD CONSTRAINT expected_receipts_pkey PRIMARY KEY (id);


--
-- Name: ingredient_lot_consumption ingredient_lot_consumption_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.ingredient_lot_consumption
    ADD CONSTRAINT ingredient_lot_consumption_pkey PRIMARY KEY (id);


--
-- Name: inventory_adjustments inventory_adjustments_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.inventory_adjustments
    ADD CONSTRAINT inventory_adjustments_pkey PRIMARY KEY (id);


--
-- Name: inventory_snapshots inventory_snapshots_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.inventory_snapshots
    ADD CONSTRAINT inventory_snapshots_pkey PRIMARY KEY (id);


--
-- Name: inventory_snapshots inventory_snapshots_run_lot_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.inventory_snapshots
    ADD CONSTRAINT inventory_snapshots_run_lot_key UNIQUE (job_run_id, lot_id);


--
-- Name: key_actor_sessions key_actor_sessions_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.key_actor_sessions
    ADD CONSTRAINT key_actor_sessions_pkey PRIMARY KEY (id);


--
-- Name: key_actor_sessions key_actor_sessions_token_hash_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.key_actor_sessions
    ADD CONSTRAINT key_actor_sessions_token_hash_key UNIQUE (token_hash);


--
-- Name: key_device_attempts key_device_attempts_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.key_device_attempts
    ADD CONSTRAINT key_device_attempts_pkey PRIMARY KEY (id);


--
-- Name: key_device_audit key_device_audit_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.key_device_audit
    ADD CONSTRAINT key_device_audit_pkey PRIMARY KEY (id);


--
-- Name: key_devices key_devices_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.key_devices
    ADD CONSTRAINT key_devices_pkey PRIMARY KEY (id);


--
-- Name: key_devices key_devices_secret_hash_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.key_devices
    ADD CONSTRAINT key_devices_secret_hash_key UNIQUE (secret_hash);


--
-- Name: key_session_attempts key_session_attempts_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.key_session_attempts
    ADD CONSTRAINT key_session_attempts_pkey PRIMARY KEY (id);


--
-- Name: ledger_corrections ledger_corrections_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.ledger_corrections
    ADD CONSTRAINT ledger_corrections_pkey PRIMARY KEY (id);


--
-- Name: line_capacity_modes line_capacity_modes_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.line_capacity_modes
    ADD CONSTRAINT line_capacity_modes_pkey PRIMARY KEY (id);


--
-- Name: lot_events lot_events_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.lot_events
    ADD CONSTRAINT lot_events_pkey PRIMARY KEY (id);


--
-- Name: lot_moves lot_moves_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.lot_moves
    ADD CONSTRAINT lot_moves_pkey PRIMARY KEY (id);


--
-- Name: lot_moves lot_moves_ticket_id_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.lot_moves
    ADD CONSTRAINT lot_moves_ticket_id_key UNIQUE (ticket_id);


--
-- Name: lot_reassignments lot_reassignments_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.lot_reassignments
    ADD CONSTRAINT lot_reassignments_pkey PRIMARY KEY (id);


--
-- Name: lot_supplier_codes lot_supplier_codes_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.lot_supplier_codes
    ADD CONSTRAINT lot_supplier_codes_pkey PRIMARY KEY (id);


--
-- Name: lots lots_code_format_chk; Type: CHECK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE public.lots
    ADD CONSTRAINT lots_code_format_chk CHECK (((lot_code ~ '^[A-Z0-9][A-Z0-9 ./#-]{2,49}$'::text) AND (lot_code !~ '(ENE|ABR|AGO|DIC|SET) '::text))) NOT VALID;


--
-- Name: lots lots_lot_uuid_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.lots
    ADD CONSTRAINT lots_lot_uuid_key UNIQUE (lot_uuid);


--
-- Name: lots lots_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.lots
    ADD CONSTRAINT lots_pkey PRIMARY KEY (id);


--
-- Name: lots lots_product_id_lot_code_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.lots
    ADD CONSTRAINT lots_product_id_lot_code_key UNIQUE (product_id, lot_code);


--
-- Name: migration_markers migration_markers_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.migration_markers
    ADD CONSTRAINT migration_markers_pkey PRIMARY KEY (name);


--
-- Name: notes notes_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.notes
    ADD CONSTRAINT notes_pkey PRIMARY KEY (id);


--
-- Name: oauth_tokens oauth_tokens_email_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.oauth_tokens
    ADD CONSTRAINT oauth_tokens_email_key UNIQUE (email);


--
-- Name: oauth_tokens oauth_tokens_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.oauth_tokens
    ADD CONSTRAINT oauth_tokens_pkey PRIMARY KEY (id);


--
-- Name: person_choices person_choices_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.person_choices
    ADD CONSTRAINT person_choices_pkey PRIMARY KEY (actor_id);


--
-- Name: person_choices person_choices_sort_order_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.person_choices
    ADD CONSTRAINT person_choices_sort_order_key UNIQUE (sort_order);


--
-- Name: product_allergens product_allergens_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.product_allergens
    ADD CONSTRAINT product_allergens_pkey PRIMARY KEY (id);


--
-- Name: product_allergens product_allergens_product_id_allergen_id_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.product_allergens
    ADD CONSTRAINT product_allergens_product_id_allergen_id_key UNIQUE (product_id, allergen_id);


--
-- Name: product_bom product_bom_finished_product_id_component_product_id_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.product_bom
    ADD CONSTRAINT product_bom_finished_product_id_component_product_id_key UNIQUE (finished_product_id, component_product_id);


--
-- Name: product_bom product_bom_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.product_bom
    ADD CONSTRAINT product_bom_pkey PRIMARY KEY (id);


--
-- Name: product_line_assignments product_line_assignments_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.product_line_assignments
    ADD CONSTRAINT product_line_assignments_pkey PRIMARY KEY (id);


--
-- Name: product_line_assignments product_line_assignments_product_id_line_id_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.product_line_assignments
    ADD CONSTRAINT product_line_assignments_product_id_line_id_key UNIQUE (product_id, line_id);


--
-- Name: product_verification_history product_verification_history_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.product_verification_history
    ADD CONSTRAINT product_verification_history_pkey PRIMARY KEY (id);


--
-- Name: production_lines production_lines_line_code_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.production_lines
    ADD CONSTRAINT production_lines_line_code_key UNIQUE (line_code);


--
-- Name: production_lines production_lines_name_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.production_lines
    ADD CONSTRAINT production_lines_name_key UNIQUE (name);


--
-- Name: production_lines production_lines_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.production_lines
    ADD CONSTRAINT production_lines_pkey PRIMARY KEY (id);


--
-- Name: production_runs production_runs_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.production_runs
    ADD CONSTRAINT production_runs_pkey PRIMARY KEY (id);


--
-- Name: production_schedule production_schedule_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.production_schedule
    ADD CONSTRAINT production_schedule_pkey PRIMARY KEY (id);


--
-- Name: production_schedule production_schedule_schedule_date_line_id_product_id_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.production_schedule
    ADD CONSTRAINT production_schedule_schedule_date_line_id_product_id_key UNIQUE (schedule_date, line_id, product_id);


--
-- Name: products products_name_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.products
    ADD CONSTRAINT products_name_key UNIQUE (name);


--
-- Name: products products_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.products
    ADD CONSTRAINT products_pkey PRIMARY KEY (id);


--
-- Name: purchase_documents purchase_documents_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.purchase_documents
    ADD CONSTRAINT purchase_documents_pkey PRIMARY KEY (id);


--
-- Name: purchase_documents purchase_documents_storage_path_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.purchase_documents
    ADD CONSTRAINT purchase_documents_storage_path_key UNIQUE (storage_path);


--
-- Name: reassignment_reason_codes reassignment_reason_codes_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.reassignment_reason_codes
    ADD CONSTRAINT reassignment_reason_codes_pkey PRIMARY KEY (code);


--
-- Name: receipt_counters receipt_counters_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.receipt_counters
    ADD CONSTRAINT receipt_counters_pkey PRIMARY KEY (prefix, business_date);


--
-- Name: reconciliation_flags reconciliation_flags_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.reconciliation_flags
    ADD CONSTRAINT reconciliation_flags_pkey PRIMARY KEY (id);


--
-- Name: reconciliation_runs reconciliation_runs_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.reconciliation_runs
    ADD CONSTRAINT reconciliation_runs_pkey PRIMARY KEY (id);


--
-- Name: run_coverage run_coverage_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.run_coverage
    ADD CONSTRAINT run_coverage_pkey PRIMARY KEY (id);


--
-- Name: run_coverage run_coverage_run_id_sales_order_line_id_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.run_coverage
    ADD CONSTRAINT run_coverage_run_id_sales_order_line_id_key UNIQUE (run_id, sales_order_line_id);


--
-- Name: sales_order_allocation_reactivations sales_order_allocation_reactivations_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_order_allocation_reactivations
    ADD CONSTRAINT sales_order_allocation_reactivations_pkey PRIMARY KEY (transaction_id, sales_order_line_id);


--
-- Name: sales_order_allocations sales_order_allocations_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_order_allocations
    ADD CONSTRAINT sales_order_allocations_pkey PRIMARY KEY (id);


--
-- Name: sales_order_create_receipts sales_order_create_receipts_order_id_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_order_create_receipts
    ADD CONSTRAINT sales_order_create_receipts_order_id_key UNIQUE (order_id);


--
-- Name: sales_order_create_receipts sales_order_create_receipts_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_order_create_receipts
    ADD CONSTRAINT sales_order_create_receipts_pkey PRIMARY KEY (customer_id, external_order_reference);


--
-- Name: sales_order_flags sales_order_flags_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_order_flags
    ADD CONSTRAINT sales_order_flags_pkey PRIMARY KEY (so_number);


--
-- Name: sales_order_lines sales_order_lines_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_order_lines
    ADD CONSTRAINT sales_order_lines_pkey PRIMARY KEY (id);


--
-- Name: sales_order_number_counters sales_order_number_counters_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_order_number_counters
    ADD CONSTRAINT sales_order_number_counters_pkey PRIMARY KEY (order_day);


--
-- Name: sales_order_shipments sales_order_shipments_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_order_shipments
    ADD CONSTRAINT sales_order_shipments_pkey PRIMARY KEY (id);


--
-- Name: sales_orders sales_orders_order_number_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_orders
    ADD CONSTRAINT sales_orders_order_number_key UNIQUE (order_number);


--
-- Name: sales_orders sales_orders_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_orders
    ADD CONSTRAINT sales_orders_pkey PRIMARY KEY (id);


--
-- Name: scheduling_config scheduling_config_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.scheduling_config
    ADD CONSTRAINT scheduling_config_pkey PRIMARY KEY (key);


--
-- Name: search_aliases search_aliases_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.search_aliases
    ADD CONSTRAINT search_aliases_pkey PRIMARY KEY (id);


--
-- Name: shift_confirmations shift_confirmations_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shift_confirmations
    ADD CONSTRAINT shift_confirmations_pkey PRIMARY KEY (id);


--
-- Name: ship_order_commit_receipts ship_order_commit_receipts_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.ship_order_commit_receipts
    ADD CONSTRAINT ship_order_commit_receipts_pkey PRIMARY KEY (id);


--
-- Name: shipment_lines shipment_lines_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shipment_lines
    ADD CONSTRAINT shipment_lines_pkey PRIMARY KEY (id);


--
-- Name: shipments shipments_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shipments
    ADD CONSTRAINT shipments_pkey PRIMARY KEY (id);


--
-- Name: shortage_evidence_claims shortage_evidence_claims_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shortage_evidence_claims
    ADD CONSTRAINT shortage_evidence_claims_pkey PRIMARY KEY (id);


--
-- Name: shortage_flags shortage_flags_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shortage_flags
    ADD CONSTRAINT shortage_flags_pkey PRIMARY KEY (id);


--
-- Name: supplier_product_aliases supplier_product_aliases_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.supplier_product_aliases
    ADD CONSTRAINT supplier_product_aliases_pkey PRIMARY KEY (id);


--
-- Name: suppliers suppliers_name_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.suppliers
    ADD CONSTRAINT suppliers_name_key UNIQUE (name);


--
-- Name: suppliers suppliers_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.suppliers
    ADD CONSTRAINT suppliers_pkey PRIMARY KEY (id);


--
-- Name: supply_requests supply_requests_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.supply_requests
    ADD CONSTRAINT supply_requests_pkey PRIMARY KEY (id);


--
-- Name: trace_event_lots tel_event_lot_role_uniq; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.trace_event_lots
    ADD CONSTRAINT tel_event_lot_role_uniq UNIQUE (trace_event_id, lot_id, role);


--
-- Name: ticket_attestations ticket_attestations_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.ticket_attestations
    ADD CONSTRAINT ticket_attestations_pkey PRIMARY KEY (ticket_id, kind);


--
-- Name: trace_event_lots trace_event_lots_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.trace_event_lots
    ADD CONSTRAINT trace_event_lots_pkey PRIMARY KEY (id);


--
-- Name: trace_events trace_events_event_uuid_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.trace_events
    ADD CONSTRAINT trace_events_event_uuid_key UNIQUE (event_uuid);


--
-- Name: trace_events trace_events_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.trace_events
    ADD CONSTRAINT trace_events_pkey PRIMARY KEY (id);


--
-- Name: trace_events trace_events_txn_type_uniq; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.trace_events
    ADD CONSTRAINT trace_events_txn_type_uniq UNIQUE NULLS NOT DISTINCT (transaction_id, event_type, correction_id);


--
-- Name: transaction_lines transaction_lines_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.transaction_lines
    ADD CONSTRAINT transaction_lines_pkey PRIMARY KEY (id);


--
-- Name: transaction_lot_confirmations transaction_lot_confirmations_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.transaction_lot_confirmations
    ADD CONSTRAINT transaction_lot_confirmations_pkey PRIMARY KEY (transaction_id, lot_id);


--
-- Name: transaction_substitutions transaction_substitutions_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.transaction_substitutions
    ADD CONSTRAINT transaction_substitutions_pkey PRIMARY KEY (transaction_id, ingredient_product_id);


--
-- Name: transactions transactions_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.transactions
    ADD CONSTRAINT transactions_pkey PRIMARY KEY (id);


--
-- Name: trusted_browser_attempts trusted_browser_attempts_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.trusted_browser_attempts
    ADD CONSTRAINT trusted_browser_attempts_pkey PRIMARY KEY (id);


--
-- Name: trusted_browser_audit trusted_browser_audit_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.trusted_browser_audit
    ADD CONSTRAINT trusted_browser_audit_pkey PRIMARY KEY (id);


--
-- Name: trusted_browsers trusted_browsers_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.trusted_browsers
    ADD CONSTRAINT trusted_browsers_pkey PRIMARY KEY (id);


--
-- Name: trusted_browsers trusted_browsers_secret_hash_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.trusted_browsers
    ADD CONSTRAINT trusted_browsers_secret_hash_key UNIQUE (secret_hash);


--
-- Name: batch_formulas unique_batch_ingredient; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.batch_formulas
    ADD CONSTRAINT unique_batch_ingredient UNIQUE (product_id, ingredient_product_id);


--
-- Name: write_tickets write_tickets_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.write_tickets
    ADD CONSTRAINT write_tickets_pkey PRIMARY KEY (id);


--
-- Name: write_tickets write_tickets_receipt_number_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.write_tickets
    ADD CONSTRAINT write_tickets_receipt_number_key UNIQUE (receipt_number);


--
-- Name: write_tickets write_tickets_ticket_hash_key; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.write_tickets
    ADD CONSTRAINT write_tickets_ticket_hash_key UNIQUE (ticket_hash);


--
-- Name: actor_write_audit_target_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX actor_write_audit_target_idx ON public.actor_write_audit USING btree (target_table, target_id, id);


--
-- Name: adjustment_alerts_pending_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX adjustment_alerts_pending_idx ON public.adjustment_alerts USING btree (id) WHERE (status = 'pending'::text);


--
-- Name: assistant_attachment_links_actor; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX assistant_attachment_links_actor ON public.assistant_attachment_links USING btree (actor_id, attachment_id);


--
-- Name: assistant_drafts_session; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX assistant_drafts_session ON public.assistant_drafts USING btree (session_id, created_at);


--
-- Name: assistant_sessions_actor; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX assistant_sessions_actor ON public.assistant_sessions USING btree (actor_id, updated_at DESC);


--
-- Name: attachments_shipment_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX attachments_shipment_idx ON public.attachments USING btree (shipment_id);


--
-- Name: attachments_ticket_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX attachments_ticket_idx ON public.attachments USING btree (ticket_id);


--
-- Name: customer_product_aliases_uidx; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX customer_product_aliases_uidx ON public.customer_product_aliases USING btree (customer_id, alias_key);


--
-- Name: customers_ticket_id_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX customers_ticket_id_idx ON public.customers USING btree (ticket_id) WHERE (ticket_id IS NOT NULL);


--
-- Name: exceptions_bol_photo_shipment_uniq; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX exceptions_bol_photo_shipment_uniq ON public.exceptions USING btree (shipment_id) WHERE (kind = 'BOL_PHOTO_MISSING'::text);


--
-- Name: exceptions_lot_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX exceptions_lot_idx ON public.exceptions USING btree (lot_id) WHERE (lot_id IS NOT NULL);


--
-- Name: exceptions_one_assistant_outage_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX exceptions_one_assistant_outage_idx ON public.exceptions USING btree (kind) WHERE ((kind = 'ASSISTANT_OFFLINE'::text) AND (status = ANY (ARRAY['open'::text, 'escalated'::text])));


--
-- Name: exceptions_one_hold_per_ticket_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX exceptions_one_hold_per_ticket_idx ON public.exceptions USING btree (ticket_id) WHERE (kind = 'LARGE_CORRECTION'::text);


--
-- Name: exceptions_one_kosher_hold_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX exceptions_one_kosher_hold_idx ON public.exceptions USING btree (ticket_id) WHERE (kind = 'KOSHER_ATTESTATION'::text);


--
-- Name: exceptions_one_pre_make_tag_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX exceptions_one_pre_make_tag_idx ON public.exceptions USING btree (transaction_id) WHERE (kind = 'PRE_MAKE_ADJUST'::text);


--
-- Name: exceptions_one_shortage_per_line_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX exceptions_one_shortage_per_line_idx ON public.exceptions USING btree (transaction_id, lot_id) WHERE (kind = 'SHORTAGE'::text);


--
-- Name: exceptions_open_due_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX exceptions_open_due_idx ON public.exceptions USING btree (due_at) WHERE ((status = 'open'::text) AND (due_at IS NOT NULL));


--
-- Name: exceptions_open_kind_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX exceptions_open_kind_idx ON public.exceptions USING btree (kind, opened_at) WHERE (status = ANY (ARRAY['open'::text, 'escalated'::text]));


--
-- Name: exceptions_open_owner_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX exceptions_open_owner_idx ON public.exceptions USING btree (owner_actor_id, due_at) WHERE (status = ANY (ARRAY['open'::text, 'escalated'::text]));


--
-- Name: exceptions_receipt_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX exceptions_receipt_idx ON public.exceptions USING btree (receipt_number) WHERE (receipt_number IS NOT NULL);


--
-- Name: exceptions_ticket_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX exceptions_ticket_idx ON public.exceptions USING btree (ticket_id) WHERE (ticket_id IS NOT NULL);


--
-- Name: exceptions_transaction_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX exceptions_transaction_idx ON public.exceptions USING btree (transaction_id) WHERE (transaction_id IS NOT NULL);


--
-- Name: exceptions_unidentified_open_lot_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX exceptions_unidentified_open_lot_idx ON public.exceptions USING btree (lot_id) WHERE ((kind = 'UNIDENTIFIED_LOT'::text) AND (status = ANY (ARRAY['open'::text, 'escalated'::text])));


--
-- Name: expected_receipts_ticket_id_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX expected_receipts_ticket_id_idx ON public.expected_receipts USING btree (ticket_id) WHERE (ticket_id IS NOT NULL);


--
-- Name: idx_certifications_business_date_created; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_certifications_business_date_created ON public.certifications USING btree (business_date, created_at, id);


--
-- Name: idx_customer_aliases_lower_alias; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX idx_customer_aliases_lower_alias ON public.customer_aliases USING btree (lower(alias));


--
-- Name: idx_customer_product_aliases_desc; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_customer_product_aliases_desc ON public.customer_product_aliases USING btree (customer_id, lower(regexp_replace(btrim(customer_description), '\s+'::text, ' '::text, 'g'::text))) WHERE (customer_description IS NOT NULL);


--
-- Name: idx_expected_receipts_open_match; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_expected_receipts_open_match ON public.expected_receipts USING btree (product_id, supplier_id, expected_date, id) WHERE (status = 'open'::text);


--
-- Name: idx_expected_receipts_source_doc; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_expected_receipts_source_doc ON public.expected_receipts USING btree (source_document_id) WHERE (source_document_id IS NOT NULL);


--
-- Name: idx_expected_receipts_status_date; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_expected_receipts_status_date ON public.expected_receipts USING btree (status, expected_date);


--
-- Name: idx_expected_receipts_supplier_ref; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_expected_receipts_supplier_ref ON public.expected_receipts USING btree (supplier_id, lower(regexp_replace(btrim(reference_number), '\s+'::text, ' '::text, 'g'::text))) WHERE (reference_number IS NOT NULL);


--
-- Name: idx_ilc_ingredient_lot; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_ilc_ingredient_lot ON public.ingredient_lot_consumption USING btree (ingredient_lot_id);


--
-- Name: idx_ilc_ingredient_product; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_ilc_ingredient_product ON public.ingredient_lot_consumption USING btree (ingredient_product_id);


--
-- Name: idx_ilc_transaction; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_ilc_transaction ON public.ingredient_lot_consumption USING btree (transaction_id);


--
-- Name: idx_inventory_adjustments_date; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_inventory_adjustments_date ON public.inventory_adjustments USING btree (adjusted_at DESC);


--
-- Name: idx_inventory_adjustments_product; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_inventory_adjustments_product ON public.inventory_adjustments USING btree (product_id);


--
-- Name: idx_inventory_adjustments_type; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_inventory_adjustments_type ON public.inventory_adjustments USING btree (adjustment_type);


--
-- Name: idx_ledger_corrections_created_at; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_ledger_corrections_created_at ON public.ledger_corrections USING btree (created_at);


--
-- Name: idx_ledger_corrections_target; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_ledger_corrections_target ON public.ledger_corrections USING btree (target_table, target_id, created_at, id);


--
-- Name: idx_lot_reassignments_date; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_lot_reassignments_date ON public.lot_reassignments USING btree (reassigned_at DESC);


--
-- Name: idx_lot_reassignments_lot_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_lot_reassignments_lot_id ON public.lot_reassignments USING btree (lot_id);


--
-- Name: idx_lot_supplier_codes_lot_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_lot_supplier_codes_lot_id ON public.lot_supplier_codes USING btree (lot_id);


--
-- Name: idx_lot_supplier_codes_supplier_lot; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_lot_supplier_codes_supplier_lot ON public.lot_supplier_codes USING btree (lower(supplier_lot_code));


--
-- Name: idx_lots_product_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_lots_product_id ON public.lots USING btree (product_id);


--
-- Name: idx_lots_supplier_lot_code; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_lots_supplier_lot_code ON public.lots USING btree (lower(supplier_lot_code));


--
-- Name: idx_notes_category; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_notes_category ON public.notes USING btree (category);


--
-- Name: idx_notes_due_date; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_notes_due_date ON public.notes USING btree (due_date) WHERE (due_date IS NOT NULL);


--
-- Name: idx_notes_entity; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_notes_entity ON public.notes USING btree (entity_type, entity_id) WHERE (entity_type IS NOT NULL);


--
-- Name: idx_notes_status; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_notes_status ON public.notes USING btree (status);


--
-- Name: idx_product_allergens_product; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_product_allergens_product ON public.product_allergens USING btree (product_id);


--
-- Name: idx_product_bom_component; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_product_bom_component ON public.product_bom USING btree (component_product_id);


--
-- Name: idx_product_bom_finished; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_product_bom_finished ON public.product_bom USING btree (finished_product_id);


--
-- Name: idx_product_verification_history_product; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_product_verification_history_product ON public.product_verification_history USING btree (product_id);


--
-- Name: idx_production_runs_planned_date; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_production_runs_planned_date ON public.production_runs USING btree (planned_date);


--
-- Name: idx_production_runs_status; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_production_runs_status ON public.production_runs USING btree (status);


--
-- Name: idx_products_name_trgm; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_products_name_trgm ON public.products USING gin (name public.gin_trgm_ops);


--
-- Name: idx_products_production_context; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_products_production_context ON public.products USING btree (production_context) WHERE ((production_context)::text <> 'standard'::text);


--
-- Name: idx_products_verification_status; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_products_verification_status ON public.products USING btree (verification_status) WHERE ((verification_status)::text <> 'verified'::text);


--
-- Name: idx_purchase_documents_kind; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_purchase_documents_kind ON public.purchase_documents USING btree (document_kind);


--
-- Name: idx_purchase_documents_sha256; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_purchase_documents_sha256 ON public.purchase_documents USING btree (file_sha256);


--
-- Name: idx_run_coverage_sales_order_line_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_run_coverage_sales_order_line_id ON public.run_coverage USING btree (sales_order_line_id);


--
-- Name: idx_sales_order_lines_order; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_sales_order_lines_order ON public.sales_order_lines USING btree (sales_order_id);


--
-- Name: idx_sales_order_lines_product; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_sales_order_lines_product ON public.sales_order_lines USING btree (product_id);


--
-- Name: idx_sales_order_shipments_line; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_sales_order_shipments_line ON public.sales_order_shipments USING btree (sales_order_line_id);


--
-- Name: idx_sales_order_shipments_txn; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_sales_order_shipments_txn ON public.sales_order_shipments USING btree (transaction_id);


--
-- Name: idx_sales_orders_customer; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_sales_orders_customer ON public.sales_orders USING btree (customer_id);


--
-- Name: idx_sales_orders_customer_po; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_sales_orders_customer_po ON public.sales_orders USING btree (customer_id, lower(regexp_replace(btrim(customer_po), '\s+'::text, ' '::text, 'g'::text))) WHERE (customer_po IS NOT NULL);


--
-- Name: idx_sales_orders_ship_date; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_sales_orders_ship_date ON public.sales_orders USING btree (requested_ship_date);


--
-- Name: idx_sales_orders_source_doc; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_sales_orders_source_doc ON public.sales_orders USING btree (source_document_id) WHERE (source_document_id IS NOT NULL);


--
-- Name: idx_sales_orders_state; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_sales_orders_state ON public.sales_orders USING btree (state);


--
-- Name: idx_sales_orders_status; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_sales_orders_status ON public.sales_orders USING btree (status);


--
-- Name: idx_shipment_lines_product_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_shipment_lines_product_id ON public.shipment_lines USING btree (product_id);


--
-- Name: idx_shipment_lines_shipment_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_shipment_lines_shipment_id ON public.shipment_lines USING btree (shipment_id);


--
-- Name: idx_shipment_lines_transaction_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_shipment_lines_transaction_id ON public.shipment_lines USING btree (transaction_id);


--
-- Name: idx_shipments_customer_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_shipments_customer_id ON public.shipments USING btree (customer_id);


--
-- Name: idx_shipments_sales_order_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_shipments_sales_order_id ON public.shipments USING btree (sales_order_id);


--
-- Name: idx_shipments_shipped_at; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_shipments_shipped_at ON public.shipments USING btree (shipped_at);


--
-- Name: idx_sos_sales_order_line_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_sos_sales_order_line_id ON public.sales_order_shipments USING btree (sales_order_line_id);


--
-- Name: idx_sos_shipped_at; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_sos_shipped_at ON public.sales_order_shipments USING btree (shipped_at);


--
-- Name: idx_sos_transaction_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_sos_transaction_id ON public.sales_order_shipments USING btree (transaction_id);


--
-- Name: idx_supply_requests_product; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_supply_requests_product ON public.supply_requests USING btree (product_id) WHERE (product_id IS NOT NULL);


--
-- Name: idx_supply_requests_status_created; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_supply_requests_status_created ON public.supply_requests USING btree (status, created_at DESC, id DESC);


--
-- Name: idx_transaction_lines_lot_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_transaction_lines_lot_id ON public.transaction_lines USING btree (lot_id);


--
-- Name: idx_transactions_adjust_reason; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_transactions_adjust_reason ON public.transactions USING btree (adjust_reason) WHERE (adjust_reason IS NOT NULL);


--
-- Name: idx_transactions_bol_reference; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_transactions_bol_reference ON public.transactions USING btree (bol_reference) WHERE (bol_reference IS NOT NULL);


--
-- Name: idx_transactions_customer_name; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_transactions_customer_name ON public.transactions USING btree (customer_name) WHERE (customer_name IS NOT NULL);


--
-- Name: idx_transactions_expected_receipt; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_transactions_expected_receipt ON public.transactions USING btree (expected_receipt_id) WHERE (expected_receipt_id IS NOT NULL);


--
-- Name: idx_transactions_order_reference; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_transactions_order_reference ON public.transactions USING btree (order_reference) WHERE (order_reference IS NOT NULL);


--
-- Name: idx_transactions_shipper_code; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_transactions_shipper_code ON public.transactions USING btree (shipper_code) WHERE (shipper_code IS NOT NULL);


--
-- Name: idx_transactions_status; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_transactions_status ON public.transactions USING btree (status);


--
-- Name: idx_transactions_timestamp; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_transactions_timestamp ON public.transactions USING btree ("timestamp" DESC);


--
-- Name: key_actor_sessions_open_actor; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX key_actor_sessions_open_actor ON public.key_actor_sessions USING btree (actor_id) WHERE (ended_at IS NULL);


--
-- Name: key_device_attempts_time; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX key_device_attempts_time ON public.key_device_attempts USING btree (attempted_at);


--
-- Name: key_devices_open_actor; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX key_devices_open_actor ON public.key_devices USING btree (actor_id) WHERE (revoked_at IS NULL);


--
-- Name: key_session_attempts_time; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX key_session_attempts_time ON public.key_session_attempts USING btree (attempted_at);


--
-- Name: lot_events_one_kosher_downgrade_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX lot_events_one_kosher_downgrade_idx ON public.lot_events USING btree (transaction_id, lot_id) WHERE (event = 'kosher_downgrade'::text);


--
-- Name: lot_moves_latest_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX lot_moves_latest_idx ON public.lot_moves USING btree (lot_id, moved_at DESC, id DESC);


--
-- Name: lots_product_code_norm_uniq; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX lots_product_code_norm_uniq ON public.lots USING btree (product_id, regexp_replace(regexp_replace(upper(btrim(lot_code)), '\s+'::text, ' '::text, 'g'::text), '\s+LOT$'::text, ''::text)) WHERE (status IS DISTINCT FROM 'merged'::text);


--
-- Name: lots_supplier_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX lots_supplier_idx ON public.lots USING btree (supplier_id) WHERE (supplier_id IS NOT NULL);


--
-- Name: lots_unidentified_due_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX lots_unidentified_due_idx ON public.lots USING btree (identify_by) WHERE (identity_status = 'unidentified'::text);


--
-- Name: products_odoo_code_unique; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX products_odoo_code_unique ON public.products USING btree (odoo_code) WHERE (odoo_code IS NOT NULL);


--
-- Name: reconciliation_flags_run_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX reconciliation_flags_run_idx ON public.reconciliation_flags USING btree (run_id, id);


--
-- Name: reconciliation_runs_plant_date_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX reconciliation_runs_plant_date_idx ON public.reconciliation_runs USING btree (plant_date, id DESC);


--
-- Name: sales_order_lines_ticket_id_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX sales_order_lines_ticket_id_idx ON public.sales_order_lines USING btree (ticket_id) WHERE (ticket_id IS NOT NULL);


--
-- Name: sales_order_receipts_reference_uniq; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX sales_order_receipts_reference_uniq ON public.sales_order_create_receipts USING btree (external_order_reference);


--
-- Name: sales_orders_customer_external_reference_uniq; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX sales_orders_customer_external_reference_uniq ON public.sales_orders USING btree (customer_id, external_order_reference) WHERE (external_order_reference IS NOT NULL);


--
-- Name: sales_orders_external_reference_uniq; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX sales_orders_external_reference_uniq ON public.sales_orders USING btree (external_order_reference) WHERE (external_order_reference IS NOT NULL);


--
-- Name: sales_orders_ticket_id_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX sales_orders_ticket_id_idx ON public.sales_orders USING btree (ticket_id) WHERE (ticket_id IS NOT NULL);


--
-- Name: search_aliases_active_norm_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX search_aliases_active_norm_idx ON public.search_aliases USING btree (alias_norm) WHERE active;


--
-- Name: search_aliases_target_uniq; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX search_aliases_target_uniq ON public.search_aliases USING btree (kind, alias_norm, COALESCE(product_id, 0), COALESCE(customer_id, 0), COALESCE(supplier_id, 0));


--
-- Name: shift_confirmations_day_actor_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX shift_confirmations_day_actor_idx ON public.shift_confirmations USING btree (business_date, actor_id, confirmed_at DESC);


--
-- Name: ship_order_commit_receipts_recent_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX ship_order_commit_receipts_recent_idx ON public.ship_order_commit_receipts USING btree (sales_order_id, request_hash, created_at DESC);


--
-- Name: shipments_ticket_uniq; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX shipments_ticket_uniq ON public.shipments USING btree (ticket_id) WHERE (ticket_id IS NOT NULL);


--
-- Name: shortage_evidence_claims_exception_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX shortage_evidence_claims_exception_idx ON public.shortage_evidence_claims USING btree (exception_id);


--
-- Name: shortage_evidence_claims_receipt_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX shortage_evidence_claims_receipt_idx ON public.shortage_evidence_claims USING btree (evidence_ticket_id, lot_id);


--
-- Name: shortage_flags_one_per_line_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX shortage_flags_one_per_line_idx ON public.shortage_flags USING btree (transaction_id, lot_id);


--
-- Name: shortage_flags_open_due_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX shortage_flags_open_due_idx ON public.shortage_flags USING btree (due_at) WHERE (status = 'open'::text);


--
-- Name: shortage_flags_open_lot_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX shortage_flags_open_lot_idx ON public.shortage_flags USING btree (lot_id) WHERE (status = ANY (ARRAY['open'::text, 'escalated'::text]));


--
-- Name: shortage_flags_open_product_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX shortage_flags_open_product_idx ON public.shortage_flags USING btree (product_id) WHERE (status = ANY (ARRAY['open'::text, 'escalated'::text]));


--
-- Name: shortage_flags_transaction_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX shortage_flags_transaction_idx ON public.shortage_flags USING btree (transaction_id);


--
-- Name: soa_active_lot_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX soa_active_lot_idx ON public.sales_order_allocations USING btree (lot_id) WHERE ((status = 'active'::text) AND (lot_id IS NOT NULL));


--
-- Name: soa_active_lot_uniq; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX soa_active_lot_uniq ON public.sales_order_allocations USING btree (sales_order_line_id, lot_id) WHERE ((status = 'active'::text) AND (lot_id IS NOT NULL));


--
-- Name: soa_active_product_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX soa_active_product_idx ON public.sales_order_allocations USING btree (product_id) WHERE (status = 'active'::text);


--
-- Name: soa_active_sku_uniq; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX soa_active_sku_uniq ON public.sales_order_allocations USING btree (sales_order_line_id) WHERE ((status = 'active'::text) AND (lot_id IS NULL));


--
-- Name: soa_order_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX soa_order_idx ON public.sales_order_allocations USING btree (sales_order_id);


--
-- Name: soa_ship_txn_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX soa_ship_txn_idx ON public.sales_order_allocations USING btree (ship_transaction_id) WHERE (ship_transaction_id IS NOT NULL);


--
-- Name: supplier_product_aliases_uidx; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX supplier_product_aliases_uidx ON public.supplier_product_aliases USING btree (supplier_id, lower(regexp_replace(btrim(vendor_description), '\s+'::text, ' '::text, 'g'::text)));


--
-- Name: suppliers_name_norm_uidx; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX suppliers_name_norm_uidx ON public.suppliers USING btree (public.supplier_name_norm(name));


--
-- Name: suppliers_short_code_unique; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX suppliers_short_code_unique ON public.suppliers USING btree (short_code);


--
-- Name: tel_lot_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX tel_lot_idx ON public.trace_event_lots USING btree (lot_id);


--
-- Name: tel_lot_role_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX tel_lot_role_idx ON public.trace_event_lots USING btree (lot_id, role);


--
-- Name: trace_events_late_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX trace_events_late_idx ON public.trace_events USING btree (business_date) WHERE late_recorded;


--
-- Name: trace_events_occurred_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX trace_events_occurred_idx ON public.trace_events USING btree (occurred_at);


--
-- Name: trace_events_txn_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX trace_events_txn_idx ON public.trace_events USING btree (transaction_id);


--
-- Name: transactions_entered_by_actor_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX transactions_entered_by_actor_idx ON public.transactions USING btree (entered_by_actor_id) WHERE (entered_by_actor_id IS NOT NULL);


--
-- Name: transactions_reason_code_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX transactions_reason_code_idx ON public.transactions USING btree (reason_code) WHERE (reason_code IS NOT NULL);


--
-- Name: transactions_receipt_number_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX transactions_receipt_number_idx ON public.transactions USING btree (receipt_number) WHERE (receipt_number IS NOT NULL);


--
-- Name: transactions_supplier_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX transactions_supplier_idx ON public.transactions USING btree (supplier_id) WHERE (supplier_id IS NOT NULL);


--
-- Name: transactions_ticket_id_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX transactions_ticket_id_idx ON public.transactions USING btree (ticket_id) WHERE (ticket_id IS NOT NULL);


--
-- Name: trusted_browser_attempts_time; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX trusted_browser_attempts_time ON public.trusted_browser_attempts USING btree (attempted_at);


--
-- Name: trusted_browsers_pending_code; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX trusted_browsers_pending_code ON public.trusted_browsers USING btree (pairing_code_hash) WHERE (status = 'pending'::text);


--
-- Name: uq_certifications_original_business_date; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_certifications_original_business_date ON public.certifications USING btree (business_date) WHERE (supersedes_certification_id IS NULL);


--
-- Name: write_tickets_actor_prepared_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX write_tickets_actor_prepared_idx ON public.write_tickets USING btree (actor_id, prepared_at DESC);


--
-- Name: write_tickets_awaiting_approval_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX write_tickets_awaiting_approval_idx ON public.write_tickets USING btree (prepared_at) WHERE (status = 'awaiting_approval'::text);


--
-- Name: write_tickets_customer_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX write_tickets_customer_idx ON public.write_tickets USING btree ((((result_ref ->> 'customer_id'::text))::bigint)) WHERE (result_ref ? 'customer_id'::text);


--
-- Name: write_tickets_make_attempt_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX write_tickets_make_attempt_idx ON public.write_tickets USING btree (((payload ->> 'entry_attempt_id'::text))) WHERE ((action = 'make'::text) AND (payload ? 'entry_attempt_id'::text));


--
-- Name: write_tickets_open_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX write_tickets_open_idx ON public.write_tickets USING btree (status) WHERE (status = 'prepared'::text);


--
-- Name: write_tickets_order_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX write_tickets_order_idx ON public.write_tickets USING btree ((((result_ref ->> 'order_id'::text))::bigint)) WHERE (result_ref ? 'order_id'::text);


--
-- Name: write_tickets_order_reference_uniq; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX write_tickets_order_reference_uniq ON public.write_tickets USING btree (COALESCE((payload ->> 'external_order_reference'::text), receipt_number)) WHERE ((action = 'create_order'::text) AND (status = 'committed'::text) AND (receipt_number IS NOT NULL));


--
-- Name: write_tickets_supersession_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX write_tickets_supersession_idx ON public.write_tickets USING btree (operator_id, action, payload_hash) WHERE (status = 'prepared'::text);


--
-- Name: write_tickets_void_correction_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX write_tickets_void_correction_idx ON public.write_tickets USING btree (((result_ref ->> 'correction_id'::text))) WHERE ((action = 'void'::text) AND (status = 'committed'::text));


--
-- Name: inventory_summary _RETURN; Type: RULE; Schema: public; Owner: -
--

CREATE OR REPLACE VIEW public.inventory_summary AS
 SELECT p.id,
    p.name,
    p.type,
    COALESCE(sum(tl.quantity_lb), (0)::numeric) AS on_hand
   FROM ((public.products p
     LEFT JOIN public.lots l ON ((l.product_id = p.id)))
     LEFT JOIN ( SELECT cl.id,
            cl.transaction_id,
            cl.product_id,
            cl.lot_id,
            cl.quantity_lb,
            cl.created_at,
            cl.created_at_source,
            cl.latest_correction_id,
            cl.latest_correction_created_at,
            cl.latest_correction_operator_id,
            cl.effective_record
           FROM (public.ledger_current_transaction_lines cl
             JOIN public.ledger_current_transactions ct ON ((ct.id = cl.transaction_id)))
          WHERE (ct.effective_status = 'posted'::text)) tl ON ((tl.lot_id = l.id)))
  WHERE (COALESCE(p.active, true) = true)
  GROUP BY p.id
  ORDER BY p.type, p.name;


--
-- Name: lot_balances _RETURN; Type: RULE; Schema: public; Owner: -
--

CREATE OR REPLACE VIEW public.lot_balances AS
 SELECT l.id,
    l.lot_code,
    l.created_at,
    p.name AS product,
    p.type,
    COALESCE(sum(tl.quantity_lb), (0)::numeric) AS balance
   FROM ((public.lots l
     JOIN public.products p ON ((p.id = l.product_id)))
     LEFT JOIN ( SELECT cl.id,
            cl.transaction_id,
            cl.product_id,
            cl.lot_id,
            cl.quantity_lb,
            cl.created_at,
            cl.created_at_source,
            cl.latest_correction_id,
            cl.latest_correction_created_at,
            cl.latest_correction_operator_id,
            cl.effective_record
           FROM (public.ledger_current_transaction_lines cl
             JOIN public.ledger_current_transactions ct ON ((ct.id = cl.transaction_id)))
          WHERE (ct.effective_status = 'posted'::text)) tl ON ((tl.lot_id = l.id)))
  GROUP BY l.id, p.id
 HAVING (COALESCE(sum(tl.quantity_lb), (0)::numeric) > (0)::numeric)
  ORDER BY l.created_at DESC;


--
-- Name: low_stock_alerts _RETURN; Type: RULE; Schema: public; Owner: -
--

CREATE OR REPLACE VIEW public.low_stock_alerts AS
 SELECT p.id,
    p.name,
    COALESCE(sum(tl.quantity_lb), (0)::numeric) AS on_hand
   FROM ((public.products p
     LEFT JOIN public.lots l ON ((l.product_id = p.id)))
     LEFT JOIN ( SELECT cl.id,
            cl.transaction_id,
            cl.product_id,
            cl.lot_id,
            cl.quantity_lb,
            cl.created_at,
            cl.created_at_source,
            cl.latest_correction_id,
            cl.latest_correction_created_at,
            cl.latest_correction_operator_id,
            cl.effective_record
           FROM (public.ledger_current_transaction_lines cl
             JOIN public.ledger_current_transactions ct ON ((ct.id = cl.transaction_id)))
          WHERE (ct.effective_status = 'posted'::text)) tl ON ((tl.lot_id = l.id)))
  WHERE ((p.type = 'ingredient'::text) AND (COALESCE(p.active, true) = true))
  GROUP BY p.id
 HAVING (COALESCE(sum(tl.quantity_lb), (0)::numeric) < (100)::numeric)
  ORDER BY COALESCE(sum(tl.quantity_lb), (0)::numeric);


--
-- Name: open_orders_summary _RETURN; Type: RULE; Schema: public; Owner: -
--

CREATE OR REPLACE VIEW public.open_orders_summary AS
 SELECT so.id,
    so.order_number,
    c.name AS customer,
    so.order_date,
    so.requested_ship_date,
    so.status,
    count(sol.id) AS line_count,
    sum(sol.quantity_lb) AS total_lb_ordered,
    sum(sol.quantity_shipped_lb) AS total_lb_shipped,
    (sum(sol.quantity_lb) - sum(sol.quantity_shipped_lb)) AS remaining_lb,
        CASE
            WHEN ((so.requested_ship_date < CURRENT_DATE) AND (so.status <> ALL (ARRAY['shipped'::text, 'invoiced'::text, 'cancelled'::text]))) THEN true
            ELSE false
        END AS overdue
   FROM ((public.sales_orders so
     JOIN public.customers c ON ((c.id = so.customer_id)))
     JOIN public.sales_order_lines sol ON ((sol.sales_order_id = so.id)))
  WHERE (so.status <> ALL (ARRAY['invoiced'::text, 'cancelled'::text]))
  GROUP BY so.id, c.name
  ORDER BY so.requested_ship_date;


--
-- Name: production_history _RETURN; Type: RULE; Schema: public; Owner: -
--

CREATE OR REPLACE VIEW public.production_history AS
 SELECT t.id,
    t."timestamp",
    p.name AS product,
    l.lot_code,
    abs(sum(
        CASE
            WHEN (tl.quantity_lb > (0)::numeric) THEN tl.quantity_lb
            ELSE (0)::numeric
        END)) AS quantity_made
   FROM (((public.ledger_current_transactions t
     JOIN public.ledger_current_transaction_lines tl ON ((tl.transaction_id = t.id)))
     JOIN public.lots l ON ((l.id = tl.lot_id)))
     JOIN public.products p ON ((p.id = tl.product_id)))
  WHERE ((t.effective_status = 'posted'::text) AND ((t.type = 'make'::text) AND (tl.quantity_lb > (0)::numeric)))
  GROUP BY t.id, t."timestamp", p.id, l.id
  ORDER BY t."timestamp" DESC;


--
-- Name: lot_events a12_append_only; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER a12_append_only BEFORE DELETE OR UPDATE ON public.lot_events FOR EACH ROW EXECUTE FUNCTION public.ledger_block_append_only_change();


--
-- Name: ticket_attestations a12_append_only; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER a12_append_only BEFORE DELETE OR UPDATE ON public.ticket_attestations FOR EACH ROW EXECUTE FUNCTION public.ledger_block_append_only_change();


--
-- Name: lot_moves a5_evidence_append_only; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER a5_evidence_append_only BEFORE DELETE OR UPDATE ON public.lot_moves FOR EACH ROW EXECUTE FUNCTION public.ledger_block_append_only_change();


--
-- Name: transaction_lot_confirmations a5_evidence_append_only; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER a5_evidence_append_only BEFORE DELETE OR UPDATE ON public.transaction_lot_confirmations FOR EACH ROW EXECUTE FUNCTION public.ledger_block_append_only_change();


--
-- Name: transaction_substitutions a5_evidence_append_only; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER a5_evidence_append_only BEFORE DELETE OR UPDATE ON public.transaction_substitutions FOR EACH ROW EXECUTE FUNCTION public.ledger_block_append_only_change();


--
-- Name: lots a5_lot_supplier_immutable; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER a5_lot_supplier_immutable BEFORE UPDATE OF supplier_id ON public.lots FOR EACH ROW EXECUTE FUNCTION public.a5_lot_supplier_immutable();


--
-- Name: actor_write_audit actor_write_audit_append_only; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER actor_write_audit_append_only BEFORE DELETE OR UPDATE ON public.actor_write_audit FOR EACH ROW EXECUTE FUNCTION public.ledger_block_append_only_change();


--
-- Name: attachments attachment_provenance; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER attachment_provenance BEFORE UPDATE ON public.attachments FOR EACH ROW EXECUTE FUNCTION public.protect_attachment_provenance();


--
-- Name: inventory_snapshots inventory_snapshots_append_only; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER inventory_snapshots_append_only BEFORE DELETE OR UPDATE ON public.inventory_snapshots FOR EACH ROW EXECUTE FUNCTION public.ledger_block_append_only_change();


--
-- Name: lots lot_kosher_tier_guard; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER lot_kosher_tier_guard BEFORE INSERT OR UPDATE ON public.lots FOR EACH ROW EXECUTE FUNCTION public.lot_kosher_tier_guard();


--
-- Name: reconciliation_flags reconciliation_flags_append_only; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER reconciliation_flags_append_only BEFORE DELETE OR UPDATE ON public.reconciliation_flags FOR EACH ROW EXECUTE FUNCTION public.ledger_block_append_only_change();


--
-- Name: reconciliation_runs reconciliation_runs_append_only; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER reconciliation_runs_append_only BEFORE DELETE OR UPDATE ON public.reconciliation_runs FOR EACH ROW EXECUTE FUNCTION public.ledger_block_append_only_change();


--
-- Name: shift_confirmations shift_confirmations_append_only; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER shift_confirmations_append_only BEFORE DELETE OR UPDATE ON public.shift_confirmations FOR EACH ROW EXECUTE FUNCTION public.ledger_block_append_only_change();


--
-- Name: certifications trg_certifications_append_only; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trg_certifications_append_only BEFORE DELETE OR UPDATE ON public.certifications FOR EACH ROW EXECUTE FUNCTION public.ledger_block_append_only_change();


--
-- Name: certifications trg_certifications_created_at; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trg_certifications_created_at BEFORE INSERT ON public.certifications FOR EACH ROW EXECUTE FUNCTION public.ledger_force_new_created_at();


--
-- Name: customers trg_customer_updated; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trg_customer_updated BEFORE UPDATE ON public.customers FOR EACH ROW EXECUTE FUNCTION public.update_sales_order_timestamp();


--
-- Name: ingredient_lot_consumption trg_ingredient_lot_consumption_created_at; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trg_ingredient_lot_consumption_created_at BEFORE INSERT OR UPDATE ON public.ingredient_lot_consumption FOR EACH ROW EXECUTE FUNCTION public.ledger_enforce_created_at();


--
-- Name: inventory_adjustments trg_inventory_adjustments_created_at; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trg_inventory_adjustments_created_at BEFORE INSERT OR UPDATE ON public.inventory_adjustments FOR EACH ROW EXECUTE FUNCTION public.ledger_enforce_created_at();


--
-- Name: ledger_corrections trg_ledger_corrections_append_only; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trg_ledger_corrections_append_only BEFORE DELETE OR UPDATE ON public.ledger_corrections FOR EACH ROW EXECUTE FUNCTION public.ledger_block_append_only_change();


--
-- Name: ledger_corrections trg_ledger_corrections_created_at; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trg_ledger_corrections_created_at BEFORE INSERT ON public.ledger_corrections FOR EACH ROW EXECUTE FUNCTION public.ledger_force_new_created_at();


--
-- Name: lot_reassignments trg_lot_reassignments_created_at; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trg_lot_reassignments_created_at BEFORE INSERT OR UPDATE ON public.lot_reassignments FOR EACH ROW EXECUTE FUNCTION public.ledger_enforce_created_at();


--
-- Name: lot_supplier_codes trg_lot_supplier_codes_created_at; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trg_lot_supplier_codes_created_at BEFORE INSERT OR UPDATE ON public.lot_supplier_codes FOR EACH ROW EXECUTE FUNCTION public.ledger_enforce_created_at();


--
-- Name: lots trg_lots_created_at; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trg_lots_created_at BEFORE INSERT OR UPDATE ON public.lots FOR EACH ROW EXECUTE FUNCTION public.ledger_enforce_created_at();


--
-- Name: sales_orders trg_order_number; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trg_order_number BEFORE INSERT ON public.sales_orders FOR EACH ROW WHEN (((new.order_number IS NULL) OR (new.order_number = ''::text))) EXECUTE FUNCTION public.generate_order_number();


--
-- Name: production_schedule trg_production_schedule_created_at; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trg_production_schedule_created_at BEFORE INSERT OR UPDATE ON public.production_schedule FOR EACH ROW EXECUTE FUNCTION public.ledger_enforce_created_at();


--
-- Name: sales_order_lines trg_sales_order_lines_created_at; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trg_sales_order_lines_created_at BEFORE INSERT OR UPDATE ON public.sales_order_lines FOR EACH ROW EXECUTE FUNCTION public.ledger_enforce_created_at();


--
-- Name: sales_order_shipments trg_sales_order_shipments_created_at; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trg_sales_order_shipments_created_at BEFORE INSERT OR UPDATE ON public.sales_order_shipments FOR EACH ROW EXECUTE FUNCTION public.ledger_enforce_created_at();


--
-- Name: sales_orders trg_sales_order_updated; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trg_sales_order_updated BEFORE UPDATE ON public.sales_orders FOR EACH ROW EXECUTE FUNCTION public.update_sales_order_timestamp();


--
-- Name: sales_orders trg_sales_orders_created_at; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trg_sales_orders_created_at BEFORE INSERT OR UPDATE ON public.sales_orders FOR EACH ROW EXECUTE FUNCTION public.ledger_enforce_created_at();


--
-- Name: shipment_lines trg_shipment_lines_created_at; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trg_shipment_lines_created_at BEFORE INSERT OR UPDATE ON public.shipment_lines FOR EACH ROW EXECUTE FUNCTION public.ledger_enforce_created_at();


--
-- Name: shipments trg_shipments_created_at; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trg_shipments_created_at BEFORE INSERT OR UPDATE ON public.shipments FOR EACH ROW EXECUTE FUNCTION public.ledger_enforce_created_at();


--
-- Name: trace_event_lots trg_trace_event_lots_append_only; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trg_trace_event_lots_append_only BEFORE DELETE OR UPDATE ON public.trace_event_lots FOR EACH ROW EXECUTE FUNCTION public.ledger_block_append_only_change();


--
-- Name: trace_event_lots trg_trace_event_lots_created_at; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trg_trace_event_lots_created_at BEFORE INSERT OR UPDATE ON public.trace_event_lots FOR EACH ROW EXECUTE FUNCTION public.ledger_enforce_created_at();


--
-- Name: trace_events trg_trace_events_append_only; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trg_trace_events_append_only BEFORE DELETE OR UPDATE ON public.trace_events FOR EACH ROW EXECUTE FUNCTION public.ledger_block_append_only_change();


--
-- Name: trace_events trg_trace_events_created_at; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trg_trace_events_created_at BEFORE INSERT OR UPDATE ON public.trace_events FOR EACH ROW EXECUTE FUNCTION public.ledger_enforce_created_at();


--
-- Name: transaction_lines trg_transaction_lines_created_at; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trg_transaction_lines_created_at BEFORE INSERT OR UPDATE ON public.transaction_lines FOR EACH ROW EXECUTE FUNCTION public.ledger_enforce_created_at();


--
-- Name: transaction_lines trg_transaction_lines_original_append_only; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trg_transaction_lines_original_append_only BEFORE DELETE OR UPDATE ON public.transaction_lines FOR EACH ROW EXECUTE FUNCTION public.ledger_block_append_only_change();


--
-- Name: transactions trg_transactions_business_time; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trg_transactions_business_time BEFORE INSERT ON public.transactions FOR EACH ROW EXECUTE FUNCTION public.ledger_fill_transaction_business_time();


--
-- Name: transactions trg_transactions_created_at; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trg_transactions_created_at BEFORE INSERT OR UPDATE ON public.transactions FOR EACH ROW EXECUTE FUNCTION public.ledger_enforce_created_at();


--
-- Name: transactions trg_transactions_original_append_only; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trg_transactions_original_append_only BEFORE DELETE OR UPDATE ON public.transactions FOR EACH ROW EXECUTE FUNCTION public.ledger_block_append_only_change();


--
-- Name: trusted_browser_audit trusted_browser_audit_append_only; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER trusted_browser_audit_append_only BEFORE DELETE OR UPDATE ON public.trusted_browser_audit FOR EACH ROW EXECUTE FUNCTION public.ledger_block_append_only_change();


--
-- Name: write_tickets write_tickets_preserve_committed; Type: TRIGGER; Schema: public; Owner: -
--

CREATE TRIGGER write_tickets_preserve_committed BEFORE DELETE OR UPDATE ON public.write_tickets FOR EACH ROW EXECUTE FUNCTION public.write_ticket_preserve_committed();


--
-- Name: actor_write_audit actor_write_audit_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.actor_write_audit
    ADD CONSTRAINT actor_write_audit_actor_id_fkey FOREIGN KEY (actor_id) REFERENCES public.actors(id);


--
-- Name: actor_write_audit actor_write_audit_trusted_browser_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.actor_write_audit
    ADD CONSTRAINT actor_write_audit_trusted_browser_id_fkey FOREIGN KEY (trusted_browser_id) REFERENCES public.trusted_browsers(id);


--
-- Name: assistant_attachment_links assistant_attachment_links_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assistant_attachment_links
    ADD CONSTRAINT assistant_attachment_links_actor_id_fkey FOREIGN KEY (actor_id) REFERENCES public.actors(id);


--
-- Name: assistant_attachment_links assistant_attachment_links_attachment_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assistant_attachment_links
    ADD CONSTRAINT assistant_attachment_links_attachment_id_fkey FOREIGN KEY (attachment_id) REFERENCES public.attachments(id);


--
-- Name: assistant_attachment_links assistant_attachment_links_session_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assistant_attachment_links
    ADD CONSTRAINT assistant_attachment_links_session_id_fkey FOREIGN KEY (session_id) REFERENCES public.assistant_sessions(id);


--
-- Name: assistant_drafts assistant_drafts_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assistant_drafts
    ADD CONSTRAINT assistant_drafts_actor_id_fkey FOREIGN KEY (actor_id) REFERENCES public.actors(id);


--
-- Name: assistant_drafts assistant_drafts_session_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assistant_drafts
    ADD CONSTRAINT assistant_drafts_session_id_fkey FOREIGN KEY (session_id) REFERENCES public.assistant_sessions(id);


--
-- Name: assistant_sessions assistant_sessions_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assistant_sessions
    ADD CONSTRAINT assistant_sessions_actor_id_fkey FOREIGN KEY (actor_id) REFERENCES public.actors(id);


--
-- Name: assistant_turns assistant_turns_session_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assistant_turns
    ADD CONSTRAINT assistant_turns_session_id_fkey FOREIGN KEY (session_id) REFERENCES public.assistant_sessions(id);


--
-- Name: assistant_unmatched_words assistant_unmatched_words_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assistant_unmatched_words
    ADD CONSTRAINT assistant_unmatched_words_actor_id_fkey FOREIGN KEY (actor_id) REFERENCES public.actors(id);


--
-- Name: assistant_unmatched_words assistant_unmatched_words_session_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.assistant_unmatched_words
    ADD CONSTRAINT assistant_unmatched_words_session_id_fkey FOREIGN KEY (session_id) REFERENCES public.assistant_sessions(id);


--
-- Name: attachments attachments_exception_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.attachments
    ADD CONSTRAINT attachments_exception_id_fkey FOREIGN KEY (exception_id) REFERENCES public.exceptions(id);


--
-- Name: attachments attachments_shipment_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.attachments
    ADD CONSTRAINT attachments_shipment_id_fkey FOREIGN KEY (shipment_id) REFERENCES public.shipments(id);


--
-- Name: attachments attachments_ticket_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.attachments
    ADD CONSTRAINT attachments_ticket_id_fkey FOREIGN KEY (ticket_id) REFERENCES public.write_tickets(id);


--
-- Name: attachments attachments_transaction_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.attachments
    ADD CONSTRAINT attachments_transaction_id_fkey FOREIGN KEY (transaction_id) REFERENCES public.transactions(id);


--
-- Name: attachments attachments_uploaded_by_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.attachments
    ADD CONSTRAINT attachments_uploaded_by_actor_id_fkey FOREIGN KEY (uploaded_by_actor_id) REFERENCES public.actors(id);


--
-- Name: batch_formulas batch_formulas_ingredient_product_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.batch_formulas
    ADD CONSTRAINT batch_formulas_ingredient_product_id_fkey FOREIGN KEY (ingredient_product_id) REFERENCES public.products(id);


--
-- Name: batch_formulas batch_formulas_product_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.batch_formulas
    ADD CONSTRAINT batch_formulas_product_id_fkey FOREIGN KEY (product_id) REFERENCES public.products(id);


--
-- Name: bom_lines bom_lines_bom_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.bom_lines
    ADD CONSTRAINT bom_lines_bom_id_fkey FOREIGN KEY (bom_id) REFERENCES public.boms(id);


--
-- Name: certifications certifications_supersedes_certification_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.certifications
    ADD CONSTRAINT certifications_supersedes_certification_id_fkey FOREIGN KEY (supersedes_certification_id) REFERENCES public.certifications(id);


--
-- Name: correction_reason_legacy_codes correction_reason_legacy_codes_reason_code_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.correction_reason_legacy_codes
    ADD CONSTRAINT correction_reason_legacy_codes_reason_code_fkey FOREIGN KEY (reason_code) REFERENCES public.correction_reasons(code);


--
-- Name: customer_aliases customer_aliases_customer_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.customer_aliases
    ADD CONSTRAINT customer_aliases_customer_id_fkey FOREIGN KEY (customer_id) REFERENCES public.customers(id) ON DELETE CASCADE;


--
-- Name: customer_product_aliases customer_product_aliases_customer_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.customer_product_aliases
    ADD CONSTRAINT customer_product_aliases_customer_id_fkey FOREIGN KEY (customer_id) REFERENCES public.customers(id);


--
-- Name: customer_product_aliases customer_product_aliases_product_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.customer_product_aliases
    ADD CONSTRAINT customer_product_aliases_product_id_fkey FOREIGN KEY (product_id) REFERENCES public.products(id);


--
-- Name: customers customers_ticket_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.customers
    ADD CONSTRAINT customers_ticket_id_fkey FOREIGN KEY (ticket_id) REFERENCES public.write_tickets(id);


--
-- Name: exceptions exceptions_lot_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.exceptions
    ADD CONSTRAINT exceptions_lot_id_fkey FOREIGN KEY (lot_id) REFERENCES public.lots(id);


--
-- Name: exceptions exceptions_owner_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.exceptions
    ADD CONSTRAINT exceptions_owner_actor_id_fkey FOREIGN KEY (owner_actor_id) REFERENCES public.actors(id);


--
-- Name: exceptions exceptions_product_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.exceptions
    ADD CONSTRAINT exceptions_product_id_fkey FOREIGN KEY (product_id) REFERENCES public.products(id);


--
-- Name: exceptions exceptions_resolution_receipt_number_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.exceptions
    ADD CONSTRAINT exceptions_resolution_receipt_number_fkey FOREIGN KEY (resolution_receipt_number) REFERENCES public.write_tickets(receipt_number);


--
-- Name: exceptions exceptions_resolution_ticket_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.exceptions
    ADD CONSTRAINT exceptions_resolution_ticket_id_fkey FOREIGN KEY (resolution_ticket_id) REFERENCES public.write_tickets(id);


--
-- Name: exceptions exceptions_resolved_by_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.exceptions
    ADD CONSTRAINT exceptions_resolved_by_actor_id_fkey FOREIGN KEY (resolved_by_actor_id) REFERENCES public.actors(id);


--
-- Name: exceptions exceptions_sales_order_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.exceptions
    ADD CONSTRAINT exceptions_sales_order_id_fkey FOREIGN KEY (sales_order_id) REFERENCES public.sales_orders(id);


--
-- Name: exceptions exceptions_shipment_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.exceptions
    ADD CONSTRAINT exceptions_shipment_id_fkey FOREIGN KEY (shipment_id) REFERENCES public.shipments(id);


--
-- Name: exceptions exceptions_ticket_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.exceptions
    ADD CONSTRAINT exceptions_ticket_id_fkey FOREIGN KEY (ticket_id) REFERENCES public.write_tickets(id);


--
-- Name: exceptions exceptions_transaction_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.exceptions
    ADD CONSTRAINT exceptions_transaction_id_fkey FOREIGN KEY (transaction_id) REFERENCES public.transactions(id);


--
-- Name: expected_receipts expected_receipts_product_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.expected_receipts
    ADD CONSTRAINT expected_receipts_product_id_fkey FOREIGN KEY (product_id) REFERENCES public.products(id);


--
-- Name: expected_receipts expected_receipts_source_document_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.expected_receipts
    ADD CONSTRAINT expected_receipts_source_document_id_fkey FOREIGN KEY (source_document_id) REFERENCES public.purchase_documents(id);


--
-- Name: expected_receipts expected_receipts_supplier_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.expected_receipts
    ADD CONSTRAINT expected_receipts_supplier_id_fkey FOREIGN KEY (supplier_id) REFERENCES public.suppliers(id);


--
-- Name: expected_receipts expected_receipts_ticket_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.expected_receipts
    ADD CONSTRAINT expected_receipts_ticket_id_fkey FOREIGN KEY (ticket_id) REFERENCES public.write_tickets(id);


--
-- Name: ingredient_lot_consumption ingredient_lot_consumption_ingredient_lot_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.ingredient_lot_consumption
    ADD CONSTRAINT ingredient_lot_consumption_ingredient_lot_id_fkey FOREIGN KEY (ingredient_lot_id) REFERENCES public.lots(id);


--
-- Name: ingredient_lot_consumption ingredient_lot_consumption_ingredient_product_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.ingredient_lot_consumption
    ADD CONSTRAINT ingredient_lot_consumption_ingredient_product_id_fkey FOREIGN KEY (ingredient_product_id) REFERENCES public.products(id);


--
-- Name: ingredient_lot_consumption ingredient_lot_consumption_transaction_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.ingredient_lot_consumption
    ADD CONSTRAINT ingredient_lot_consumption_transaction_id_fkey FOREIGN KEY (transaction_id) REFERENCES public.transactions(id) ON DELETE CASCADE;


--
-- Name: inventory_snapshots inventory_snapshots_job_run_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.inventory_snapshots
    ADD CONSTRAINT inventory_snapshots_job_run_id_fkey FOREIGN KEY (job_run_id) REFERENCES public.reconciliation_runs(id) DEFERRABLE INITIALLY DEFERRED;


--
-- Name: key_actor_sessions key_actor_sessions_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.key_actor_sessions
    ADD CONSTRAINT key_actor_sessions_actor_id_fkey FOREIGN KEY (actor_id) REFERENCES public.actors(id);


--
-- Name: key_actor_sessions key_actor_sessions_device_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.key_actor_sessions
    ADD CONSTRAINT key_actor_sessions_device_id_fkey FOREIGN KEY (device_id) REFERENCES public.key_devices(id);


--
-- Name: key_device_attempts key_device_attempts_device_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.key_device_attempts
    ADD CONSTRAINT key_device_attempts_device_id_fkey FOREIGN KEY (device_id) REFERENCES public.key_devices(id);


--
-- Name: key_device_audit key_device_audit_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.key_device_audit
    ADD CONSTRAINT key_device_audit_actor_id_fkey FOREIGN KEY (actor_id) REFERENCES public.actors(id);


--
-- Name: key_device_audit key_device_audit_by_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.key_device_audit
    ADD CONSTRAINT key_device_audit_by_actor_id_fkey FOREIGN KEY (by_actor_id) REFERENCES public.actors(id);


--
-- Name: key_device_audit key_device_audit_device_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.key_device_audit
    ADD CONSTRAINT key_device_audit_device_id_fkey FOREIGN KEY (device_id) REFERENCES public.key_devices(id);


--
-- Name: key_devices key_devices_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.key_devices
    ADD CONSTRAINT key_devices_actor_id_fkey FOREIGN KEY (actor_id) REFERENCES public.actors(id);


--
-- Name: key_devices key_devices_revoked_by_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.key_devices
    ADD CONSTRAINT key_devices_revoked_by_fkey FOREIGN KEY (revoked_by) REFERENCES public.actors(id);


--
-- Name: ledger_corrections ledger_corrections_entered_by_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.ledger_corrections
    ADD CONSTRAINT ledger_corrections_entered_by_actor_id_fkey FOREIGN KEY (entered_by_actor_id) REFERENCES public.actors(id);


--
-- Name: line_capacity_modes line_capacity_modes_line_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.line_capacity_modes
    ADD CONSTRAINT line_capacity_modes_line_id_fkey FOREIGN KEY (line_id) REFERENCES public.production_lines(id);


--
-- Name: lot_events lot_events_entered_by_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.lot_events
    ADD CONSTRAINT lot_events_entered_by_actor_id_fkey FOREIGN KEY (entered_by_actor_id) REFERENCES public.actors(id);


--
-- Name: lot_events lot_events_lot_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.lot_events
    ADD CONSTRAINT lot_events_lot_id_fkey FOREIGN KEY (lot_id) REFERENCES public.lots(id);


--
-- Name: lot_events lot_events_ticket_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.lot_events
    ADD CONSTRAINT lot_events_ticket_id_fkey FOREIGN KEY (ticket_id) REFERENCES public.write_tickets(id);


--
-- Name: lot_events lot_events_transaction_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.lot_events
    ADD CONSTRAINT lot_events_transaction_id_fkey FOREIGN KEY (transaction_id) REFERENCES public.transactions(id);


--
-- Name: lot_moves lot_moves_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.lot_moves
    ADD CONSTRAINT lot_moves_actor_id_fkey FOREIGN KEY (actor_id) REFERENCES public.actors(id);


--
-- Name: lot_moves lot_moves_lot_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.lot_moves
    ADD CONSTRAINT lot_moves_lot_id_fkey FOREIGN KEY (lot_id) REFERENCES public.lots(id);


--
-- Name: lot_moves lot_moves_ticket_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.lot_moves
    ADD CONSTRAINT lot_moves_ticket_id_fkey FOREIGN KEY (ticket_id) REFERENCES public.write_tickets(id);


--
-- Name: lot_supplier_codes lot_supplier_codes_lot_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.lot_supplier_codes
    ADD CONSTRAINT lot_supplier_codes_lot_id_fkey FOREIGN KEY (lot_id) REFERENCES public.lots(id) ON DELETE CASCADE;


--
-- Name: lot_supplier_codes lot_supplier_codes_supplier_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.lot_supplier_codes
    ADD CONSTRAINT lot_supplier_codes_supplier_id_fkey FOREIGN KEY (supplier_id) REFERENCES public.suppliers(id);


--
-- Name: lots lots_kosher_attested_by_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.lots
    ADD CONSTRAINT lots_kosher_attested_by_actor_id_fkey FOREIGN KEY (kosher_attested_by_actor_id) REFERENCES public.actors(id);


--
-- Name: lots lots_merged_into_lot_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.lots
    ADD CONSTRAINT lots_merged_into_lot_id_fkey FOREIGN KEY (merged_into_lot_id) REFERENCES public.lots(id);


--
-- Name: lots lots_product_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.lots
    ADD CONSTRAINT lots_product_id_fkey FOREIGN KEY (product_id) REFERENCES public.products(id);


--
-- Name: lots lots_supplier_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.lots
    ADD CONSTRAINT lots_supplier_id_fkey FOREIGN KEY (supplier_id) REFERENCES public.suppliers(id);


--
-- Name: person_choices person_choices_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.person_choices
    ADD CONSTRAINT person_choices_actor_id_fkey FOREIGN KEY (actor_id) REFERENCES public.actors(id);


--
-- Name: product_allergens product_allergens_allergen_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.product_allergens
    ADD CONSTRAINT product_allergens_allergen_id_fkey FOREIGN KEY (allergen_id) REFERENCES public.allergens(id) ON DELETE CASCADE;


--
-- Name: product_allergens product_allergens_product_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.product_allergens
    ADD CONSTRAINT product_allergens_product_id_fkey FOREIGN KEY (product_id) REFERENCES public.products(id) ON DELETE CASCADE;


--
-- Name: product_bom product_bom_component_product_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.product_bom
    ADD CONSTRAINT product_bom_component_product_id_fkey FOREIGN KEY (component_product_id) REFERENCES public.products(id);


--
-- Name: product_bom product_bom_finished_product_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.product_bom
    ADD CONSTRAINT product_bom_finished_product_id_fkey FOREIGN KEY (finished_product_id) REFERENCES public.products(id) ON DELETE CASCADE;


--
-- Name: product_line_assignments product_line_assignments_line_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.product_line_assignments
    ADD CONSTRAINT product_line_assignments_line_id_fkey FOREIGN KEY (line_id) REFERENCES public.production_lines(id);


--
-- Name: product_line_assignments product_line_assignments_product_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.product_line_assignments
    ADD CONSTRAINT product_line_assignments_product_id_fkey FOREIGN KEY (product_id) REFERENCES public.products(id);


--
-- Name: production_runs production_runs_line_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.production_runs
    ADD CONSTRAINT production_runs_line_id_fkey FOREIGN KEY (line_id) REFERENCES public.production_lines(id);


--
-- Name: production_runs production_runs_product_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.production_runs
    ADD CONSTRAINT production_runs_product_id_fkey FOREIGN KEY (product_id) REFERENCES public.products(id);


--
-- Name: production_schedule production_schedule_line_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.production_schedule
    ADD CONSTRAINT production_schedule_line_id_fkey FOREIGN KEY (line_id) REFERENCES public.production_lines(id);


--
-- Name: production_schedule production_schedule_product_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.production_schedule
    ADD CONSTRAINT production_schedule_product_id_fkey FOREIGN KEY (product_id) REFERENCES public.products(id);


--
-- Name: products products_parent_batch_product_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.products
    ADD CONSTRAINT products_parent_batch_product_id_fkey FOREIGN KEY (parent_batch_product_id) REFERENCES public.products(id);


--
-- Name: reconciliation_flags reconciliation_flags_run_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.reconciliation_flags
    ADD CONSTRAINT reconciliation_flags_run_id_fkey FOREIGN KEY (run_id) REFERENCES public.reconciliation_runs(id) DEFERRABLE INITIALLY DEFERRED;


--
-- Name: reconciliation_runs reconciliation_runs_previous_run_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.reconciliation_runs
    ADD CONSTRAINT reconciliation_runs_previous_run_id_fkey FOREIGN KEY (previous_run_id) REFERENCES public.reconciliation_runs(id);


--
-- Name: run_coverage run_coverage_run_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.run_coverage
    ADD CONSTRAINT run_coverage_run_id_fkey FOREIGN KEY (run_id) REFERENCES public.production_runs(id);


--
-- Name: run_coverage run_coverage_sales_order_line_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.run_coverage
    ADD CONSTRAINT run_coverage_sales_order_line_id_fkey FOREIGN KEY (sales_order_line_id) REFERENCES public.sales_order_lines(id);


--
-- Name: sales_order_allocation_reactivations sales_order_allocation_reactivations_correction_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_order_allocation_reactivations
    ADD CONSTRAINT sales_order_allocation_reactivations_correction_id_fkey FOREIGN KEY (correction_id) REFERENCES public.ledger_corrections(id);


--
-- Name: sales_order_allocation_reactivations sales_order_allocation_reactivations_sales_order_line_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_order_allocation_reactivations
    ADD CONSTRAINT sales_order_allocation_reactivations_sales_order_line_id_fkey FOREIGN KEY (sales_order_line_id) REFERENCES public.sales_order_lines(id);


--
-- Name: sales_order_allocation_reactivations sales_order_allocation_reactivations_transaction_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_order_allocation_reactivations
    ADD CONSTRAINT sales_order_allocation_reactivations_transaction_id_fkey FOREIGN KEY (transaction_id) REFERENCES public.transactions(id);


--
-- Name: sales_order_allocations sales_order_allocations_last_ship_transaction_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_order_allocations
    ADD CONSTRAINT sales_order_allocations_last_ship_transaction_id_fkey FOREIGN KEY (last_ship_transaction_id) REFERENCES public.transactions(id);


--
-- Name: sales_order_allocations sales_order_allocations_lot_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_order_allocations
    ADD CONSTRAINT sales_order_allocations_lot_id_fkey FOREIGN KEY (lot_id) REFERENCES public.lots(id);


--
-- Name: sales_order_allocations sales_order_allocations_product_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_order_allocations
    ADD CONSTRAINT sales_order_allocations_product_id_fkey FOREIGN KEY (product_id) REFERENCES public.products(id);


--
-- Name: sales_order_allocations sales_order_allocations_sales_order_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_order_allocations
    ADD CONSTRAINT sales_order_allocations_sales_order_id_fkey FOREIGN KEY (sales_order_id) REFERENCES public.sales_orders(id);


--
-- Name: sales_order_allocations sales_order_allocations_sales_order_line_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_order_allocations
    ADD CONSTRAINT sales_order_allocations_sales_order_line_id_fkey FOREIGN KEY (sales_order_line_id) REFERENCES public.sales_order_lines(id);


--
-- Name: sales_order_allocations sales_order_allocations_ship_transaction_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_order_allocations
    ADD CONSTRAINT sales_order_allocations_ship_transaction_id_fkey FOREIGN KEY (ship_transaction_id) REFERENCES public.transactions(id);


--
-- Name: sales_order_allocations sales_order_allocations_split_from_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_order_allocations
    ADD CONSTRAINT sales_order_allocations_split_from_id_fkey FOREIGN KEY (split_from_id) REFERENCES public.sales_order_allocations(id);


--
-- Name: sales_order_create_receipts sales_order_create_receipts_customer_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_order_create_receipts
    ADD CONSTRAINT sales_order_create_receipts_customer_id_fkey FOREIGN KEY (customer_id) REFERENCES public.customers(id);


--
-- Name: sales_order_create_receipts sales_order_create_receipts_order_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_order_create_receipts
    ADD CONSTRAINT sales_order_create_receipts_order_id_fkey FOREIGN KEY (order_id) REFERENCES public.sales_orders(id);


--
-- Name: sales_order_lines sales_order_lines_product_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_order_lines
    ADD CONSTRAINT sales_order_lines_product_id_fkey FOREIGN KEY (product_id) REFERENCES public.products(id);


--
-- Name: sales_order_lines sales_order_lines_sales_order_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_order_lines
    ADD CONSTRAINT sales_order_lines_sales_order_id_fkey FOREIGN KEY (sales_order_id) REFERENCES public.sales_orders(id) ON DELETE CASCADE;


--
-- Name: sales_order_lines sales_order_lines_ticket_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_order_lines
    ADD CONSTRAINT sales_order_lines_ticket_id_fkey FOREIGN KEY (ticket_id) REFERENCES public.write_tickets(id);


--
-- Name: sales_order_shipments sales_order_shipments_sales_order_line_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_order_shipments
    ADD CONSTRAINT sales_order_shipments_sales_order_line_id_fkey FOREIGN KEY (sales_order_line_id) REFERENCES public.sales_order_lines(id) ON DELETE CASCADE;


--
-- Name: sales_order_shipments sales_order_shipments_transaction_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_order_shipments
    ADD CONSTRAINT sales_order_shipments_transaction_id_fkey FOREIGN KEY (transaction_id) REFERENCES public.transactions(id);


--
-- Name: sales_orders sales_orders_customer_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_orders
    ADD CONSTRAINT sales_orders_customer_id_fkey FOREIGN KEY (customer_id) REFERENCES public.customers(id);


--
-- Name: sales_orders sales_orders_related_so_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_orders
    ADD CONSTRAINT sales_orders_related_so_id_fkey FOREIGN KEY (related_so_id) REFERENCES public.sales_orders(id);


--
-- Name: sales_orders sales_orders_source_document_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_orders
    ADD CONSTRAINT sales_orders_source_document_id_fkey FOREIGN KEY (source_document_id) REFERENCES public.purchase_documents(id);


--
-- Name: sales_orders sales_orders_ticket_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sales_orders
    ADD CONSTRAINT sales_orders_ticket_id_fkey FOREIGN KEY (ticket_id) REFERENCES public.write_tickets(id);


--
-- Name: search_aliases search_aliases_created_by_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.search_aliases
    ADD CONSTRAINT search_aliases_created_by_fkey FOREIGN KEY (created_by) REFERENCES public.actors(id);


--
-- Name: search_aliases search_aliases_customer_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.search_aliases
    ADD CONSTRAINT search_aliases_customer_id_fkey FOREIGN KEY (customer_id) REFERENCES public.customers(id);


--
-- Name: search_aliases search_aliases_deactivated_by_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.search_aliases
    ADD CONSTRAINT search_aliases_deactivated_by_fkey FOREIGN KEY (deactivated_by) REFERENCES public.actors(id);


--
-- Name: search_aliases search_aliases_product_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.search_aliases
    ADD CONSTRAINT search_aliases_product_id_fkey FOREIGN KEY (product_id) REFERENCES public.products(id);


--
-- Name: search_aliases search_aliases_supplier_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.search_aliases
    ADD CONSTRAINT search_aliases_supplier_id_fkey FOREIGN KEY (supplier_id) REFERENCES public.suppliers(id);


--
-- Name: shift_confirmations shift_confirmations_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shift_confirmations
    ADD CONSTRAINT shift_confirmations_actor_id_fkey FOREIGN KEY (actor_id) REFERENCES public.actors(id);


--
-- Name: shift_confirmations shift_confirmations_exception_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shift_confirmations
    ADD CONSTRAINT shift_confirmations_exception_id_fkey FOREIGN KEY (exception_id) REFERENCES public.exceptions(id);


--
-- Name: shift_confirmations shift_confirmations_trusted_browser_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shift_confirmations
    ADD CONSTRAINT shift_confirmations_trusted_browser_id_fkey FOREIGN KEY (trusted_browser_id) REFERENCES public.trusted_browsers(id);


--
-- Name: ship_order_commit_receipts ship_order_commit_receipts_sales_order_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.ship_order_commit_receipts
    ADD CONSTRAINT ship_order_commit_receipts_sales_order_id_fkey FOREIGN KEY (sales_order_id) REFERENCES public.sales_orders(id);


--
-- Name: ship_order_commit_receipts ship_order_commit_receipts_shipment_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.ship_order_commit_receipts
    ADD CONSTRAINT ship_order_commit_receipts_shipment_id_fkey FOREIGN KEY (shipment_id) REFERENCES public.shipments(id);


--
-- Name: shipment_lines shipment_lines_product_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shipment_lines
    ADD CONSTRAINT shipment_lines_product_id_fkey FOREIGN KEY (product_id) REFERENCES public.products(id);


--
-- Name: shipment_lines shipment_lines_sales_order_line_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shipment_lines
    ADD CONSTRAINT shipment_lines_sales_order_line_id_fkey FOREIGN KEY (sales_order_line_id) REFERENCES public.sales_order_lines(id);


--
-- Name: shipment_lines shipment_lines_shipment_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shipment_lines
    ADD CONSTRAINT shipment_lines_shipment_id_fkey FOREIGN KEY (shipment_id) REFERENCES public.shipments(id);


--
-- Name: shipment_lines shipment_lines_transaction_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shipment_lines
    ADD CONSTRAINT shipment_lines_transaction_id_fkey FOREIGN KEY (transaction_id) REFERENCES public.transactions(id);


--
-- Name: shipments shipments_customer_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shipments
    ADD CONSTRAINT shipments_customer_id_fkey FOREIGN KEY (customer_id) REFERENCES public.customers(id);


--
-- Name: shipments shipments_entered_by_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shipments
    ADD CONSTRAINT shipments_entered_by_actor_id_fkey FOREIGN KEY (entered_by_actor_id) REFERENCES public.actors(id);


--
-- Name: shipments shipments_sales_order_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shipments
    ADD CONSTRAINT shipments_sales_order_id_fkey FOREIGN KEY (sales_order_id) REFERENCES public.sales_orders(id);


--
-- Name: shipments shipments_ticket_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shipments
    ADD CONSTRAINT shipments_ticket_id_fkey FOREIGN KEY (ticket_id) REFERENCES public.write_tickets(id);


--
-- Name: shipments shipments_transaction_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shipments
    ADD CONSTRAINT shipments_transaction_id_fkey FOREIGN KEY (transaction_id) REFERENCES public.transactions(id);


--
-- Name: shortage_evidence_claims shortage_evidence_claims_claimed_by_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shortage_evidence_claims
    ADD CONSTRAINT shortage_evidence_claims_claimed_by_actor_id_fkey FOREIGN KEY (claimed_by_actor_id) REFERENCES public.actors(id);


--
-- Name: shortage_evidence_claims shortage_evidence_claims_evidence_ticket_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shortage_evidence_claims
    ADD CONSTRAINT shortage_evidence_claims_evidence_ticket_id_fkey FOREIGN KEY (evidence_ticket_id) REFERENCES public.write_tickets(id);


--
-- Name: shortage_evidence_claims shortage_evidence_claims_exception_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shortage_evidence_claims
    ADD CONSTRAINT shortage_evidence_claims_exception_id_fkey FOREIGN KEY (exception_id) REFERENCES public.exceptions(id);


--
-- Name: shortage_evidence_claims shortage_evidence_claims_lot_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shortage_evidence_claims
    ADD CONSTRAINT shortage_evidence_claims_lot_id_fkey FOREIGN KEY (lot_id) REFERENCES public.lots(id);


--
-- Name: shortage_evidence_claims shortage_evidence_claims_shortage_flag_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shortage_evidence_claims
    ADD CONSTRAINT shortage_evidence_claims_shortage_flag_id_fkey FOREIGN KEY (shortage_flag_id) REFERENCES public.shortage_flags(id);


--
-- Name: shortage_flags shortage_flags_exception_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shortage_flags
    ADD CONSTRAINT shortage_flags_exception_id_fkey FOREIGN KEY (exception_id) REFERENCES public.exceptions(id);


--
-- Name: shortage_flags shortage_flags_lot_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shortage_flags
    ADD CONSTRAINT shortage_flags_lot_id_fkey FOREIGN KEY (lot_id) REFERENCES public.lots(id);


--
-- Name: shortage_flags shortage_flags_owner_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shortage_flags
    ADD CONSTRAINT shortage_flags_owner_actor_id_fkey FOREIGN KEY (owner_actor_id) REFERENCES public.actors(id);


--
-- Name: shortage_flags shortage_flags_product_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shortage_flags
    ADD CONSTRAINT shortage_flags_product_id_fkey FOREIGN KEY (product_id) REFERENCES public.products(id);


--
-- Name: shortage_flags shortage_flags_resolution_ticket_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shortage_flags
    ADD CONSTRAINT shortage_flags_resolution_ticket_id_fkey FOREIGN KEY (resolution_ticket_id) REFERENCES public.write_tickets(id);


--
-- Name: shortage_flags shortage_flags_resolved_by_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shortage_flags
    ADD CONSTRAINT shortage_flags_resolved_by_actor_id_fkey FOREIGN KEY (resolved_by_actor_id) REFERENCES public.actors(id);


--
-- Name: shortage_flags shortage_flags_transaction_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.shortage_flags
    ADD CONSTRAINT shortage_flags_transaction_id_fkey FOREIGN KEY (transaction_id) REFERENCES public.transactions(id);


--
-- Name: supplier_product_aliases supplier_product_aliases_product_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.supplier_product_aliases
    ADD CONSTRAINT supplier_product_aliases_product_id_fkey FOREIGN KEY (product_id) REFERENCES public.products(id);


--
-- Name: supplier_product_aliases supplier_product_aliases_supplier_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.supplier_product_aliases
    ADD CONSTRAINT supplier_product_aliases_supplier_id_fkey FOREIGN KEY (supplier_id) REFERENCES public.suppliers(id);


--
-- Name: supply_requests supply_requests_product_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.supply_requests
    ADD CONSTRAINT supply_requests_product_id_fkey FOREIGN KEY (product_id) REFERENCES public.products(id);


--
-- Name: ticket_attestations ticket_attestations_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.ticket_attestations
    ADD CONSTRAINT ticket_attestations_actor_id_fkey FOREIGN KEY (actor_id) REFERENCES public.actors(id);


--
-- Name: ticket_attestations ticket_attestations_ticket_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.ticket_attestations
    ADD CONSTRAINT ticket_attestations_ticket_id_fkey FOREIGN KEY (ticket_id) REFERENCES public.write_tickets(id);


--
-- Name: trace_event_lots trace_event_lots_lot_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.trace_event_lots
    ADD CONSTRAINT trace_event_lots_lot_id_fkey FOREIGN KEY (lot_id) REFERENCES public.lots(id);


--
-- Name: trace_event_lots trace_event_lots_trace_event_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.trace_event_lots
    ADD CONSTRAINT trace_event_lots_trace_event_id_fkey FOREIGN KEY (trace_event_id) REFERENCES public.trace_events(id);


--
-- Name: trace_events trace_events_correction_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.trace_events
    ADD CONSTRAINT trace_events_correction_id_fkey FOREIGN KEY (correction_id) REFERENCES public.ledger_corrections(id);


--
-- Name: trace_events trace_events_customer_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.trace_events
    ADD CONSTRAINT trace_events_customer_id_fkey FOREIGN KEY (customer_id) REFERENCES public.customers(id);


--
-- Name: trace_events trace_events_sales_order_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.trace_events
    ADD CONSTRAINT trace_events_sales_order_id_fkey FOREIGN KEY (sales_order_id) REFERENCES public.sales_orders(id);


--
-- Name: trace_events trace_events_transaction_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.trace_events
    ADD CONSTRAINT trace_events_transaction_id_fkey FOREIGN KEY (transaction_id) REFERENCES public.transactions(id);


--
-- Name: transaction_lines transaction_lines_lot_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.transaction_lines
    ADD CONSTRAINT transaction_lines_lot_id_fkey FOREIGN KEY (lot_id) REFERENCES public.lots(id);


--
-- Name: transaction_lines transaction_lines_product_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.transaction_lines
    ADD CONSTRAINT transaction_lines_product_id_fkey FOREIGN KEY (product_id) REFERENCES public.products(id);


--
-- Name: transaction_lines transaction_lines_transaction_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.transaction_lines
    ADD CONSTRAINT transaction_lines_transaction_id_fkey FOREIGN KEY (transaction_id) REFERENCES public.transactions(id);


--
-- Name: transaction_lot_confirmations transaction_lot_confirmations_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.transaction_lot_confirmations
    ADD CONSTRAINT transaction_lot_confirmations_actor_id_fkey FOREIGN KEY (actor_id) REFERENCES public.actors(id);


--
-- Name: transaction_lot_confirmations transaction_lot_confirmations_lot_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.transaction_lot_confirmations
    ADD CONSTRAINT transaction_lot_confirmations_lot_id_fkey FOREIGN KEY (lot_id) REFERENCES public.lots(id);


--
-- Name: transaction_lot_confirmations transaction_lot_confirmations_move_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.transaction_lot_confirmations
    ADD CONSTRAINT transaction_lot_confirmations_move_id_fkey FOREIGN KEY (move_id) REFERENCES public.lot_moves(id);


--
-- Name: transaction_lot_confirmations transaction_lot_confirmations_transaction_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.transaction_lot_confirmations
    ADD CONSTRAINT transaction_lot_confirmations_transaction_id_fkey FOREIGN KEY (transaction_id) REFERENCES public.transactions(id);


--
-- Name: transaction_substitutions transaction_substitutions_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.transaction_substitutions
    ADD CONSTRAINT transaction_substitutions_actor_id_fkey FOREIGN KEY (actor_id) REFERENCES public.actors(id);


--
-- Name: transaction_substitutions transaction_substitutions_ingredient_product_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.transaction_substitutions
    ADD CONSTRAINT transaction_substitutions_ingredient_product_id_fkey FOREIGN KEY (ingredient_product_id) REFERENCES public.products(id);


--
-- Name: transaction_substitutions transaction_substitutions_lot_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.transaction_substitutions
    ADD CONSTRAINT transaction_substitutions_lot_id_fkey FOREIGN KEY (lot_id) REFERENCES public.lots(id);


--
-- Name: transaction_substitutions transaction_substitutions_substitute_product_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.transaction_substitutions
    ADD CONSTRAINT transaction_substitutions_substitute_product_id_fkey FOREIGN KEY (substitute_product_id) REFERENCES public.products(id);


--
-- Name: transaction_substitutions transaction_substitutions_transaction_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.transaction_substitutions
    ADD CONSTRAINT transaction_substitutions_transaction_id_fkey FOREIGN KEY (transaction_id) REFERENCES public.transactions(id);


--
-- Name: transactions transactions_entered_by_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.transactions
    ADD CONSTRAINT transactions_entered_by_actor_id_fkey FOREIGN KEY (entered_by_actor_id) REFERENCES public.actors(id);


--
-- Name: transactions transactions_expected_receipt_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.transactions
    ADD CONSTRAINT transactions_expected_receipt_id_fkey FOREIGN KEY (expected_receipt_id) REFERENCES public.expected_receipts(id);


--
-- Name: transactions transactions_kosher_attested_by_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.transactions
    ADD CONSTRAINT transactions_kosher_attested_by_actor_id_fkey FOREIGN KEY (kosher_attested_by_actor_id) REFERENCES public.actors(id);


--
-- Name: transactions transactions_reason_code_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.transactions
    ADD CONSTRAINT transactions_reason_code_fkey FOREIGN KEY (reason_code) REFERENCES public.correction_reasons(code);


--
-- Name: transactions transactions_supplier_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.transactions
    ADD CONSTRAINT transactions_supplier_id_fkey FOREIGN KEY (supplier_id) REFERENCES public.suppliers(id);


--
-- Name: transactions transactions_ticket_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.transactions
    ADD CONSTRAINT transactions_ticket_id_fkey FOREIGN KEY (ticket_id) REFERENCES public.write_tickets(id);


--
-- Name: trusted_browser_audit trusted_browser_audit_browser_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.trusted_browser_audit
    ADD CONSTRAINT trusted_browser_audit_browser_id_fkey FOREIGN KEY (browser_id) REFERENCES public.trusted_browsers(id);


--
-- Name: trusted_browser_audit trusted_browser_audit_by_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.trusted_browser_audit
    ADD CONSTRAINT trusted_browser_audit_by_actor_id_fkey FOREIGN KEY (by_actor_id) REFERENCES public.actors(id);


--
-- Name: trusted_browsers trusted_browsers_approved_by_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.trusted_browsers
    ADD CONSTRAINT trusted_browsers_approved_by_actor_id_fkey FOREIGN KEY (approved_by_actor_id) REFERENCES public.actors(id);


--
-- Name: trusted_browsers trusted_browsers_revoked_by_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.trusted_browsers
    ADD CONSTRAINT trusted_browsers_revoked_by_actor_id_fkey FOREIGN KEY (revoked_by_actor_id) REFERENCES public.actors(id);


--
-- Name: write_tickets write_tickets_actor_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.write_tickets
    ADD CONSTRAINT write_tickets_actor_id_fkey FOREIGN KEY (actor_id) REFERENCES public.actors(id);


--
-- Name: write_tickets write_tickets_trusted_browser_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.write_tickets
    ADD CONSTRAINT write_tickets_trusted_browser_id_fkey FOREIGN KEY (trusted_browser_id) REFERENCES public.trusted_browsers(id);


--
-- Name: actor_write_audit; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.actor_write_audit ENABLE ROW LEVEL SECURITY;

--
-- Name: adjustment_alerts; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.adjustment_alerts ENABLE ROW LEVEL SECURITY;

--
-- Name: assistant_attachment_links; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.assistant_attachment_links ENABLE ROW LEVEL SECURITY;

--
-- Name: assistant_drafts; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.assistant_drafts ENABLE ROW LEVEL SECURITY;

--
-- Name: assistant_sessions; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.assistant_sessions ENABLE ROW LEVEL SECURITY;

--
-- Name: assistant_turns; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.assistant_turns ENABLE ROW LEVEL SECURITY;

--
-- Name: assistant_unmatched_words; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.assistant_unmatched_words ENABLE ROW LEVEL SECURITY;

--
-- Name: attachments; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.attachments ENABLE ROW LEVEL SECURITY;

--
-- Name: correction_reason_legacy_codes; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.correction_reason_legacy_codes ENABLE ROW LEVEL SECURITY;

--
-- Name: correction_reasons; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.correction_reasons ENABLE ROW LEVEL SECURITY;

--
-- Name: exceptions; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.exceptions ENABLE ROW LEVEL SECURITY;

--
-- Name: inventory_snapshots; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.inventory_snapshots ENABLE ROW LEVEL SECURITY;

--
-- Name: key_actor_sessions; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.key_actor_sessions ENABLE ROW LEVEL SECURITY;

--
-- Name: key_device_attempts; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.key_device_attempts ENABLE ROW LEVEL SECURITY;

--
-- Name: key_device_audit; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.key_device_audit ENABLE ROW LEVEL SECURITY;

--
-- Name: key_devices; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.key_devices ENABLE ROW LEVEL SECURITY;

--
-- Name: key_session_attempts; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.key_session_attempts ENABLE ROW LEVEL SECURITY;

--
-- Name: lot_events; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.lot_events ENABLE ROW LEVEL SECURITY;

--
-- Name: lot_moves; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.lot_moves ENABLE ROW LEVEL SECURITY;

--
-- Name: migration_markers; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.migration_markers ENABLE ROW LEVEL SECURITY;

--
-- Name: person_choices; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.person_choices ENABLE ROW LEVEL SECURITY;

--
-- Name: receipt_counters; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.receipt_counters ENABLE ROW LEVEL SECURITY;

--
-- Name: reconciliation_flags; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.reconciliation_flags ENABLE ROW LEVEL SECURITY;

--
-- Name: reconciliation_runs; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.reconciliation_runs ENABLE ROW LEVEL SECURITY;

--
-- Name: sales_order_create_receipts; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.sales_order_create_receipts ENABLE ROW LEVEL SECURITY;

--
-- Name: sales_order_number_counters; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.sales_order_number_counters ENABLE ROW LEVEL SECURITY;

--
-- Name: search_aliases; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.search_aliases ENABLE ROW LEVEL SECURITY;

--
-- Name: shift_confirmations; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.shift_confirmations ENABLE ROW LEVEL SECURITY;

--
-- Name: ship_order_commit_receipts; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.ship_order_commit_receipts ENABLE ROW LEVEL SECURITY;

--
-- Name: shortage_flags; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.shortage_flags ENABLE ROW LEVEL SECURITY;

--
-- Name: ticket_attestations; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.ticket_attestations ENABLE ROW LEVEL SECURITY;

--
-- Name: transaction_lot_confirmations; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.transaction_lot_confirmations ENABLE ROW LEVEL SECURITY;

--
-- Name: transaction_substitutions; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.transaction_substitutions ENABLE ROW LEVEL SECURITY;

--
-- Name: trusted_browser_attempts; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.trusted_browser_attempts ENABLE ROW LEVEL SECURITY;

--
-- Name: trusted_browser_audit; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.trusted_browser_audit ENABLE ROW LEVEL SECURITY;

--
-- Name: trusted_browsers; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.trusted_browsers ENABLE ROW LEVEL SECURITY;

--
-- Name: write_tickets; Type: ROW SECURITY; Schema: public; Owner: -
--

ALTER TABLE public.write_tickets ENABLE ROW LEVEL SECURITY;

--
-- PostgreSQL database dump complete
--

\unrestrict k3kynlX1Al32KqME7duiMGuj41NDGOf3cfDPeRQT5lD94TybfeeaV8pTHX7TZvC

