-- =====================================================
-- MuleGuard 360: PostgreSQL Database Schema
-- =====================================================

CREATE TABLE IF NOT EXISTS customers (
    customer_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    customer_ref VARCHAR(50) NOT NULL UNIQUE,
    full_name VARCHAR(150) NOT NULL,
    email VARCHAR(150),
    phone VARCHAR(20),
    customer_status VARCHAR(20) NOT NULL DEFAULT 'ACTIVE',
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT chk_customer_status
        CHECK (customer_status IN ('ACTIVE', 'INACTIVE', 'BLOCKED'))
);


CREATE TABLE IF NOT EXISTS accounts (
    account_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    customer_id BIGINT NOT NULL,
    account_ref VARCHAR(50) NOT NULL UNIQUE,
    account_type VARCHAR(30) NOT NULL,
    account_status VARCHAR(20) NOT NULL DEFAULT 'ACTIVE',
    currency CHAR(3) NOT NULL DEFAULT 'INR',
    opened_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT fk_account_customer
        FOREIGN KEY (customer_id)
        REFERENCES customers(customer_id),

    CONSTRAINT chk_account_status
        CHECK (account_status IN ('ACTIVE', 'INACTIVE', 'FROZEN', 'CLOSED'))
);


CREATE TABLE IF NOT EXISTS transactions (
    transaction_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    external_transaction_ref VARCHAR(100) NOT NULL UNIQUE,
    sender_account_id BIGINT NOT NULL,
    receiver_account_id BIGINT NOT NULL,
    amount NUMERIC(18, 2) NOT NULL,
    currency CHAR(3) NOT NULL DEFAULT 'INR',
    transaction_type VARCHAR(30) NOT NULL,
    channel VARCHAR(30),
    transaction_status VARCHAR(20) NOT NULL DEFAULT 'SUCCESS',
    occurred_at TIMESTAMPTZ NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,

    CONSTRAINT fk_transaction_sender
        FOREIGN KEY (sender_account_id)
        REFERENCES accounts(account_id),

    CONSTRAINT fk_transaction_receiver
        FOREIGN KEY (receiver_account_id)
        REFERENCES accounts(account_id),

    CONSTRAINT chk_transaction_amount
        CHECK (amount > 0),

    CONSTRAINT chk_different_accounts
        CHECK (sender_account_id <> receiver_account_id),

    CONSTRAINT chk_transaction_status
        CHECK (
            transaction_status IN (
                'SUCCESS', 'FAILED', 'PENDING', 'REVERSED'
            )
        )
);


CREATE TABLE IF NOT EXISTS account_relationships (
    relationship_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_account_id BIGINT NOT NULL,
    target_account_id BIGINT NOT NULL,
    relationship_type VARCHAR(40) NOT NULL,
    confidence NUMERIC(5, 4),
    evidence JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT fk_relationship_source
        FOREIGN KEY (source_account_id)
        REFERENCES accounts(account_id),

    CONSTRAINT fk_relationship_target
        FOREIGN KEY (target_account_id)
        REFERENCES accounts(account_id),

    CONSTRAINT chk_relationship_accounts
        CHECK (source_account_id <> target_account_id),

    CONSTRAINT chk_relationship_confidence
        CHECK (confidence IS NULL OR confidence BETWEEN 0 AND 1),

    CONSTRAINT uq_account_relationship
        UNIQUE (
            source_account_id,
            target_account_id,
            relationship_type
        )
);


CREATE TABLE IF NOT EXISTS alerts (
    alert_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    account_id BIGINT NOT NULL,
    transaction_id BIGINT,
    alert_type VARCHAR(50) NOT NULL,
    risk_score NUMERIC(6, 5) NOT NULL,
    risk_level VARCHAR(20) NOT NULL,
    alert_status VARCHAR(20) NOT NULL DEFAULT 'OPEN',
    explanation JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT fk_alert_account
        FOREIGN KEY (account_id)
        REFERENCES accounts(account_id),

    CONSTRAINT fk_alert_transaction
        FOREIGN KEY (transaction_id)
        REFERENCES transactions(transaction_id),

    CONSTRAINT chk_risk_score
        CHECK (risk_score BETWEEN 0 AND 1),

    CONSTRAINT chk_risk_level
        CHECK (risk_level IN ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL')),

    CONSTRAINT chk_alert_status
        CHECK (
            alert_status IN (
                'OPEN', 'UNDER_REVIEW', 'CLOSED', 'ESCALATED'
            )
        )
);


CREATE TABLE IF NOT EXISTS investigations (
    investigation_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    alert_id BIGINT NOT NULL UNIQUE,
    assigned_to VARCHAR(100),
    investigation_status VARCHAR(30) NOT NULL DEFAULT 'PENDING',
    investigation_outcome VARCHAR(40),
    notes TEXT,
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT fk_investigation_alert
        FOREIGN KEY (alert_id)
        REFERENCES alerts(alert_id),

    CONSTRAINT chk_investigation_status
        CHECK (
            investigation_status IN (
                'PENDING', 'IN_PROGRESS', 'COMPLETED'
            )
        )
);


-- =====================================================
-- Indexes for common query patterns
-- =====================================================

CREATE INDEX IF NOT EXISTS idx_accounts_customer
    ON accounts(customer_id);

CREATE INDEX IF NOT EXISTS idx_transactions_sender
    ON transactions(sender_account_id);

CREATE INDEX IF NOT EXISTS idx_transactions_receiver
    ON transactions(receiver_account_id);

CREATE INDEX IF NOT EXISTS idx_transactions_occurred
    ON transactions(occurred_at);

CREATE INDEX IF NOT EXISTS idx_relationship_source
    ON account_relationships(source_account_id);

CREATE INDEX IF NOT EXISTS idx_relationship_target
    ON account_relationships(target_account_id);

CREATE INDEX IF NOT EXISTS idx_alerts_account
    ON alerts(account_id);

CREATE INDEX IF NOT EXISTS idx_alerts_status
    ON alerts(alert_status);

CREATE INDEX IF NOT EXISTS idx_alerts_created
    ON alerts(created_at);

CREATE INDEX IF NOT EXISTS idx_transactions_metadata
    ON transactions USING GIN(metadata);

CREATE INDEX IF NOT EXISTS idx_alerts_explanation
    ON alerts USING GIN(explanation);
