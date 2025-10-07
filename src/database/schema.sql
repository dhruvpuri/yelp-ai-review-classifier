-- Yelp Review AI System Database Schema
-- SQLite database for experiment tracking, caching, and provenance

-- Main experiments table
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    config JSON NOT NULL,
    model_info JSON NOT NULL, -- Full get_model_info() result
    dataset_hash TEXT, -- SHA256 hash of dataset for provenance
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- Prompt template storage and versioning
CREATE TABLE IF NOT EXISTS prompt_templates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prompt_type TEXT NOT NULL,
    version TEXT NOT NULL,
    template_content TEXT NOT NULL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(prompt_type, version)
);

-- Track every prompt execution with full auditability
CREATE TABLE IF NOT EXISTS prompt_executions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER,
    prompt_type TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    full_prompt_text TEXT NOT NULL, -- Complete prompt sent to API
    response_id INTEGER,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (experiment_id) REFERENCES experiments (id),
    FOREIGN KEY (response_id) REFERENCES responses (id)
);

-- API response caching for development efficiency
CREATE TABLE IF NOT EXISTS api_cache (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prompt_hash TEXT UNIQUE NOT NULL, -- SHA256 of full prompt
    model_version TEXT NOT NULL,
    model_parameters JSON NOT NULL,
    response_text TEXT NOT NULL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    hit_count INTEGER DEFAULT 1
);

-- Model version tracking and audit trail
CREATE TABLE IF NOT EXISTS model_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_version TEXT NOT NULL,
    model_info JSON NOT NULL, -- Full API model info
    first_seen DATETIME DEFAULT CURRENT_TIMESTAMP,
    last_used DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- Individual response storage
CREATE TABLE IF NOT EXISTS responses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER,
    review_text TEXT,
    ground_truth_stars INTEGER,
    predicted_stars INTEGER,
    raw_response TEXT,
    is_valid_json BOOLEAN,
    processing_time REAL,
    is_adversarial BOOLEAN DEFAULT FALSE,
    perturbation_type TEXT,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (experiment_id) REFERENCES experiments (id)
);

-- Computed metrics storage
CREATE TABLE IF NOT EXISTS metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER,
    metric_name TEXT,
    metric_value REAL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (experiment_id) REFERENCES experiments (id)
);

-- Adversarial testing results
CREATE TABLE IF NOT EXISTS adversarial_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER,
    perturbation_type TEXT,
    accuracy_drop REAL,
    error_count INTEGER,
    sample_failures TEXT, -- JSON array of example failures
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (experiment_id) REFERENCES experiments (id)
);

-- Data provenance tracking
CREATE TABLE IF NOT EXISTS data_provenance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_name TEXT NOT NULL,
    dataset_split TEXT NOT NULL,
    dataset_hash TEXT NOT NULL, -- SHA256 hash
    sample_size INTEGER,
    random_seed INTEGER,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- Orchestration tracking tables
CREATE TABLE IF NOT EXISTS orchestrations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    config JSON NOT NULL,
    status TEXT NOT NULL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    completion_time DATETIME,
    total_execution_time REAL,
    workflow_compliance JSON,
    execution_trace JSON
);

CREATE TABLE IF NOT EXISTS orchestration_experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    orchestration_id INTEGER,
    experiment_id INTEGER,
    experiment_type TEXT,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (orchestration_id) REFERENCES orchestrations (id),
    FOREIGN KEY (experiment_id) REFERENCES experiments (id)
);

-- Create indexes for better query performance
CREATE INDEX IF NOT EXISTS idx_experiments_timestamp ON experiments(timestamp);
CREATE INDEX IF NOT EXISTS idx_prompt_executions_experiment ON prompt_executions(experiment_id);
CREATE INDEX IF NOT EXISTS idx_responses_experiment ON responses(experiment_id);
CREATE INDEX IF NOT EXISTS idx_metrics_experiment ON metrics(experiment_id);
CREATE INDEX IF NOT EXISTS idx_api_cache_hash ON api_cache(prompt_hash);
CREATE INDEX IF NOT EXISTS idx_model_versions_version ON model_versions(model_version);
CREATE INDEX IF NOT EXISTS idx_orchestrations_timestamp ON orchestrations(timestamp);
CREATE INDEX IF NOT EXISTS idx_orchestration_experiments_orchestration ON orchestration_experiments(orchestration_id);