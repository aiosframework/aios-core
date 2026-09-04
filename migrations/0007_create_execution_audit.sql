CREATE TABLE IF NOT EXISTS
    aios_execution_events (
        event_id BIGINT
            GENERATED ALWAYS AS IDENTITY
            PRIMARY KEY,
        execution_id UUID NOT NULL,
        component VARCHAR(16) NOT NULL,
        component_name VARCHAR(128) NOT NULL,
        outcome VARCHAR(32) NOT NULL,
        duration_ms DOUBLE PRECISION NOT NULL,
        error_type VARCHAR(128),
        session_present BOOLEAN NOT NULL,
        policy_decision VARCHAR(64),
        policy_source VARCHAR(64),
        created_at TIMESTAMPTZ NOT NULL
            DEFAULT CURRENT_TIMESTAMP,

        CONSTRAINT
            chk_aios_execution_events_component
            CHECK (
                component IN (
                    'agent',
                    'tool'
                )
            ),

        CONSTRAINT
            chk_aios_execution_events_name
            CHECK (
                char_length(
                    component_name
                ) BETWEEN 1 AND 128
            ),

        CONSTRAINT
            chk_aios_execution_events_duration
            CHECK (
                duration_ms >= 0
            ),

        CONSTRAINT
            chk_aios_execution_events_outcome
            CHECK (
                (
                    component = 'agent'
                    AND outcome IN (
                        'succeeded',
                        'approval_required',
                        'failed'
                    )
                )
                OR
                (
                    component = 'tool'
                    AND outcome IN (
                        'succeeded',
                        'failed'
                    )
                )
            ),

        CONSTRAINT
            chk_aios_execution_events_agent_policy
            CHECK (
                component <> 'agent'
                OR (
                    policy_decision IS NULL
                    AND policy_source IS NULL
                )
            )
    );

CREATE INDEX IF NOT EXISTS
    idx_aios_execution_events_execution_id
    ON aios_execution_events (
        execution_id
    );

CREATE INDEX IF NOT EXISTS
    idx_aios_execution_events_created_at
    ON aios_execution_events (
        created_at DESC
    );
