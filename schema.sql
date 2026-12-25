PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS plans (
    plan_id           TEXT PRIMARY KEY,
    plan_name         TEXT NOT NULL,
    line              TEXT NOT NULL CHECK (line IN ('mobile', 'broadband')),
    monthly_price_inr INTEGER NOT NULL CHECK (monthly_price_inr > 0),
    data_cap_gb       INTEGER NOT NULL CHECK (data_cap_gb > 0)
);

CREATE TABLE IF NOT EXISTS agents (
    agent_id     TEXT PRIMARY KEY,
    agent_name   TEXT NOT NULL,
    city         TEXT NOT NULL,
    hours_before REAL NOT NULL,
    hours_after  REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS subscribers (
    subscriber_id            TEXT PRIMARY KEY,
    name                     TEXT NOT NULL,
    phone                    TEXT,
    city                     TEXT NOT NULL,
    plan_id                  TEXT NOT NULL,
    contract                 TEXT NOT NULL,
    tenure_months            INTEGER,
    monthly_charges_inr      REAL,
    total_billed_inr         REAL,
    support_calls_30d        INTEGER,
    autopay                  TEXT NOT NULL CHECK (autopay IN ('Yes', 'No')),
    signup_date              TEXT,
    last_updated             TEXT NOT NULL,
    cancellation_reason      TEXT NOT NULL DEFAULT '',
    retention_offer_declined INTEGER NOT NULL CHECK (retention_offer_declined IN (0, 1)),
    churned                  INTEGER NOT NULL CHECK (churned IN (0, 1)),
    is_orphan_plan           INTEGER NOT NULL DEFAULT 0 CHECK (is_orphan_plan IN (0, 1)),
    is_invalid_charges       INTEGER NOT NULL DEFAULT 0 CHECK (is_invalid_charges IN (0, 1)),
    is_invalid_tenure        INTEGER NOT NULL DEFAULT 0 CHECK (is_invalid_tenure IN (0, 1)),
    is_invalid_signup_date   INTEGER NOT NULL DEFAULT 0 CHECK (is_invalid_signup_date IN (0, 1)),
    FOREIGN KEY (plan_id) REFERENCES plans(plan_id)
);

CREATE TABLE IF NOT EXISTS orphan_subscribers (
    subscriber_id            TEXT PRIMARY KEY,
    name                     TEXT NOT NULL,
    phone                    TEXT,
    city                     TEXT NOT NULL,
    plan_id                  TEXT NOT NULL,
    contract                 TEXT NOT NULL,
    tenure_months            INTEGER,
    monthly_charges_inr      REAL,
    total_billed_inr         REAL,
    support_calls_30d        INTEGER,
    autopay                  TEXT NOT NULL,
    signup_date              TEXT,
    last_updated             TEXT NOT NULL,
    cancellation_reason      TEXT NOT NULL DEFAULT '',
    retention_offer_declined INTEGER NOT NULL,
    churned                  INTEGER NOT NULL,
    is_orphan_plan           INTEGER NOT NULL,
    is_invalid_charges       INTEGER NOT NULL,
    is_invalid_tenure        INTEGER NOT NULL,
    is_invalid_signup_date   INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS monthly_usage (
    subscriber_id TEXT NOT NULL,
    month         TEXT NOT NULL,
    data_gb       REAL NOT NULL CHECK (data_gb >= 0),
    PRIMARY KEY (subscriber_id, month),
    FOREIGN KEY (subscriber_id) REFERENCES subscribers(subscriber_id)
);

CREATE TABLE IF NOT EXISTS tickets (
    ticket_id        TEXT PRIMARY KEY,
    subscriber_id    TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    category         TEXT NOT NULL,
    channel          TEXT NOT NULL,
    priority         TEXT NOT NULL,
    city             TEXT NOT NULL,
    agent_id         TEXT NOT NULL,
    resolution_hours REAL,
    text             TEXT NOT NULL,
    text_clean       TEXT NOT NULL,
    FOREIGN KEY (subscriber_id) REFERENCES subscribers(subscriber_id),
    FOREIGN KEY (agent_id) REFERENCES agents(agent_id)
);

CREATE INDEX IF NOT EXISTS idx_subscribers_plan_churn
    ON subscribers (plan_id, churned);

CREATE INDEX IF NOT EXISTS idx_subscribers_city_contract
    ON subscribers (city, contract);

CREATE INDEX IF NOT EXISTS idx_subscribers_audit_flags
    ON subscribers (is_orphan_plan, is_invalid_charges, is_invalid_tenure);

CREATE INDEX IF NOT EXISTS idx_usage_month_sub
    ON monthly_usage (month, subscriber_id);

CREATE INDEX IF NOT EXISTS idx_tickets_subscriber_created
    ON tickets (subscriber_id, created_at);

CREATE INDEX IF NOT EXISTS idx_tickets_cat_chan_city
    ON tickets (category, channel, city);

CREATE INDEX IF NOT EXISTS idx_tickets_agent_res
    ON tickets (agent_id, resolution_hours);
