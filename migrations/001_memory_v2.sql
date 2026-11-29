-- EchoMind Memory V2 Schema (PostgreSQL 16 + pgvector)
-- 权威个人记忆主库；公共健身知识库继续独立存放于 ChromaDB。

CREATE EXTENSION IF NOT EXISTS vector;

-- 1. 用户记忆设置与清空版本号（memory_epoch 纯写栅栏）
CREATE TABLE IF NOT EXISTS users_memory_settings (
    user_id      TEXT PRIMARY KEY,
    preferences  JSONB NOT NULL DEFAULT '{"profile": true, "body_metrics": true, "health": true, "metric_auto_reuse": false}'::jsonb,
    memory_epoch BIGINT NOT NULL DEFAULT 1,
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. 会话状态表（含 version / summary_version 供 Redis 缓存校对与 CAS）
CREATE TABLE IF NOT EXISTS conversations (
    conv_id           TEXT PRIMARY KEY,
    user_id           TEXT NOT NULL,
    version           BIGINT NOT NULL DEFAULT 0,
    summary_version   BIGINT NOT NULL DEFAULT 0,
    active_subject_id TEXT NOT NULL DEFAULT 'self',
    subject_frames    JSONB NOT NULL DEFAULT '{}'::jsonb,
    summarized_upto   INTEGER NOT NULL DEFAULT 0,
    last_active_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_conversations_user_active
    ON conversations (user_id, last_active_at DESC);

-- 3. 原始对话底稿（保留期内一字不删，作为摘要与情景卡片的权威来源）
CREATE TABLE IF NOT EXISTS conversation_turns (
    turn_id           TEXT PRIMARY KEY,
    conv_id           TEXT NOT NULL REFERENCES conversations(conv_id) ON DELETE CASCADE,
    user_id           TEXT NOT NULL,
    turn_seq          INTEGER NOT NULL,
    subject_id        TEXT NOT NULL DEFAULT 'self',
    subjects_involved TEXT[] NOT NULL DEFAULT ARRAY['self']::TEXT[],
    user_msg          TEXT NOT NULL,
    assistant_msg     TEXT NOT NULL,
    request_id        TEXT NOT NULL DEFAULT '',
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (conv_id, turn_seq)
);
CREATE INDEX IF NOT EXISTS idx_turns_user_conv_seq
    ON conversation_turns (user_id, conv_id, turn_seq);

-- 4. 事实记忆表（含单值/集合档案与钉选安全自述 safety_flag）
CREATE TABLE IF NOT EXISTS memory_facts (
    fact_id            TEXT PRIMARY KEY,
    user_id            TEXT NOT NULL,
    subject_id         TEXT NOT NULL DEFAULT 'self',
    field              TEXT NOT NULL,
    canonical_key      TEXT NOT NULL,
    value              JSONB NOT NULL,
    stance             TEXT NOT NULL,
    status             TEXT NOT NULL DEFAULT 'active', -- active | superseded | deleted | pending_confirm | user_denied | self_recovered | needs_confirmation
    is_single_value    BOOLEAN NOT NULL DEFAULT FALSE,
    version            INTEGER NOT NULL DEFAULT 1,
    evidence           TEXT NOT NULL DEFAULT '',
    source_turn_id     TEXT NOT NULL DEFAULT '',
    source_received_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    valid_from         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    valid_to           TIMESTAMPTZ NULL,
    expires_at         TIMESTAMPTZ NULL,
    superseded_by      TEXT NULL,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_facts_lookup
    ON memory_facts (user_id, subject_id, field, status);
-- 单值活跃事实唯一约束
CREATE UNIQUE INDEX IF NOT EXISTS uq_facts_single_active
    ON memory_facts (user_id, subject_id, field)
    WHERE status = 'active' AND is_single_value = TRUE;
-- 集合活跃事实按元素唯一约束
CREATE UNIQUE INDEX IF NOT EXISTS uq_facts_set_active
    ON memory_facts (user_id, subject_id, field, canonical_key)
    WHERE status = 'active' AND is_single_value = FALSE;

-- 5. 事实变更最小审计表（不记录敏感原值）
CREATE TABLE IF NOT EXISTS fact_events (
    event_id       TEXT PRIMARY KEY,
    fact_id        TEXT NOT NULL,
    user_id        TEXT NOT NULL,
    action         TEXT NOT NULL, -- add | supersede | remove | reject | confirm | delete | state_change
    reason         TEXT NOT NULL, -- explicit | correction | expiry | user_delete | consolidation
    old_version    INTEGER NOT NULL DEFAULT 0,
    new_version    INTEGER NOT NULL DEFAULT 1,
    source_turn_id TEXT NOT NULL DEFAULT '',
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_fact_events_user
    ON fact_events (user_id, created_at DESC);

-- 6. 多轮计算任务记忆表（由工具 JSON Schema 派生槽位）
CREATE TABLE IF NOT EXISTS task_states (
    task_id    TEXT PRIMARY KEY,
    user_id    TEXT NOT NULL,
    conv_id    TEXT NOT NULL REFERENCES conversations(conv_id) ON DELETE CASCADE,
    subject_id TEXT NOT NULL DEFAULT 'self',
    tool_name  TEXT NOT NULL,
    slots      JSONB NOT NULL DEFAULT '{}'::jsonb,
    status     TEXT NOT NULL DEFAULT 'COLLECTING', -- COLLECTING | SUSPENDED | READY | EXECUTING | COMPLETED | CANCELLED | FAILED | EXPIRED
    version    INTEGER NOT NULL DEFAULT 1,
    parent_task_id TEXT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_task_states_active
    ON task_states (conv_id, subject_id, status);

-- 7. 身体指标时序观测表（只追加，不覆盖）
CREATE TABLE IF NOT EXISTS body_metric_observations (
    obs_id         TEXT PRIMARY KEY,
    user_id        TEXT NOT NULL,
    subject_id     TEXT NOT NULL DEFAULT 'self',
    conv_id        TEXT NOT NULL,
    metric         TEXT NOT NULL, -- height_cm | weight_kg | waist_cm | hip_cm | age_years | sex
    value          JSONB NOT NULL,
    unit           TEXT NOT NULL DEFAULT '',
    is_estimate    BOOLEAN NOT NULL DEFAULT FALSE,
    scope          TEXT NOT NULL DEFAULT 'long_term', -- session | long_term
    status         TEXT NOT NULL DEFAULT 'active',
    evidence       TEXT NOT NULL DEFAULT '',
    source_turn_id TEXT NOT NULL DEFAULT '',
    observed_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at     TIMESTAMPTZ NULL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_metrics_lookup
    ON body_metric_observations (user_id, subject_id, metric, observed_at DESC)
    WHERE status = 'active';

-- 8. 请求幂等回执表
CREATE TABLE IF NOT EXISTS request_receipts (
    user_id      TEXT NOT NULL,
    conv_id      TEXT NOT NULL,
    request_id   TEXT NOT NULL,
    message_hash TEXT NOT NULL,
    message      TEXT NOT NULL,
    response     JSONB NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at   TIMESTAMPTZ NOT NULL DEFAULT (NOW() + INTERVAL '24 hours'),
    PRIMARY KEY (user_id, conv_id, request_id)
);

-- 9. 事务性 Outbox 后台任务表（支持 pending + running 超时回收）
CREATE TABLE IF NOT EXISTS memory_outbox (
    event_id      TEXT PRIMARY KEY,
    user_id       TEXT NOT NULL,
    conv_id       TEXT NOT NULL,
    job_type      TEXT NOT NULL, -- summarize | episode
    source_range  TEXT NOT NULL, -- e.g. "1-6"
    dedupe_key    TEXT NOT NULL,
    payload       JSONB NOT NULL DEFAULT '{}'::jsonb,
    status        TEXT NOT NULL DEFAULT 'pending', -- pending | running | done | failed
    attempts      INTEGER NOT NULL DEFAULT 0,
    max_attempts  INTEGER NOT NULL DEFAULT 5,
    next_run_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    lease_until   TIMESTAMPTZ NULL,
    claim_version INTEGER NOT NULL DEFAULT 0,
    epoch         BIGINT NOT NULL DEFAULT 1,
    last_error    TEXT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_outbox_inflight
    ON memory_outbox (dedupe_key)
    WHERE status IN ('pending', 'running');
CREATE INDEX IF NOT EXISTS idx_outbox_poll_pending
    ON memory_outbox (status, next_run_at);
CREATE INDEX IF NOT EXISTS idx_outbox_poll_running
    ON memory_outbox (status, lease_until)
    WHERE status = 'running';

-- 10. 结构化会话摘要表
CREATE TABLE IF NOT EXISTS conversation_summaries (
    conv_id           TEXT PRIMARY KEY REFERENCES conversations(conv_id) ON DELETE CASCADE,
    user_id           TEXT NOT NULL,
    upto_turn_seq     INTEGER NOT NULL DEFAULT 0,
    incremental_count INTEGER NOT NULL DEFAULT 0,
    content           JSONB NOT NULL DEFAULT '{"topics": [], "answered_questions": [], "decisions": [], "open_questions": []}'::jsonb,
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 11. 情景记忆卡片表（bge-m3 1024 维向量 + 原文坐标指针）
CREATE TABLE IF NOT EXISTS episodic_memories (
    episode_id        TEXT PRIMARY KEY,
    user_id           TEXT NOT NULL,
    conv_id           TEXT NOT NULL,
    subject_scope     TEXT NOT NULL DEFAULT 'self',
    source_turn_range TEXT NOT NULL, -- e.g. "3-6"
    topic             TEXT NOT NULL DEFAULT 'general',
    summary           TEXT NOT NULL,
    importance        DOUBLE PRECISION NOT NULL DEFAULT 0.5,
    embedding         vector(1024) NULL,
    embedding_model   TEXT NOT NULL DEFAULT '',
    status            TEXT NOT NULL DEFAULT 'active', -- active | deleted
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (conv_id, source_turn_range, subject_scope)
);
CREATE INDEX IF NOT EXISTS idx_episodes_user
    ON episodic_memories (user_id, subject_scope, status, created_at DESC);
