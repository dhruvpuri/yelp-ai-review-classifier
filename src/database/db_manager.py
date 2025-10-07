"""
Database manager for SQLite operations and schema initialization.
"""
import sqlite3
import os
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Manages SQLite database operations and schema initialization."""
    
    def __init__(self, db_path: str = "data/experiments.db"):
        """
        Initialize database manager.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self._ensure_db_directory()
        self._initialize_database()
    
    def _ensure_db_directory(self):
        """Ensure database directory exists."""
        db_dir = os.path.dirname(self.db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
    
    def _initialize_database(self):
        """Initialize database with schema if it doesn't exist."""
        try:
            # Read schema file
            schema_path = Path(__file__).parent / "schema.sql"
            with open(schema_path, 'r') as f:
                schema_sql = f.read()
            
            # Execute schema
            with sqlite3.connect(self.db_path) as conn:
                conn.executescript(schema_sql)
                conn.commit()
            
            logger.info(f"Database initialized at {self.db_path}")
            
        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
            raise
    
    def get_connection(self) -> sqlite3.Connection:
        """Get database connection with row factory."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row  # Enable dict-like access
        return conn
    
    def execute_query(self, query: str, params: tuple = ()) -> List[sqlite3.Row]:
        """
        Execute SELECT query and return results.
        
        Args:
            query: SQL query string
            params: Query parameters
            
        Returns:
            List of result rows
        """
        with self.get_connection() as conn:
            cursor = conn.execute(query, params)
            return cursor.fetchall()
    
    def execute_insert(self, query: str, params: tuple = ()) -> int:
        """
        Execute INSERT query and return last row ID.
        
        Args:
            query: SQL query string
            params: Query parameters
            
        Returns:
            Last inserted row ID
        """
        with self.get_connection() as conn:
            cursor = conn.execute(query, params)
            conn.commit()
            return cursor.lastrowid
    
    def execute_update(self, query: str, params: tuple = ()) -> int:
        """
        Execute UPDATE/DELETE query and return affected rows.
        
        Args:
            query: SQL query string
            params: Query parameters
            
        Returns:
            Number of affected rows
        """
        with self.get_connection() as conn:
            cursor = conn.execute(query, params)
            conn.commit()
            return cursor.rowcount
    
    def check_table_exists(self, table_name: str) -> bool:
        """Check if table exists in database."""
        query = """
        SELECT name FROM sqlite_master 
        WHERE type='table' AND name=?
        """
        result = self.execute_query(query, (table_name,))
        return len(result) > 0
    
    def get_table_info(self, table_name: str) -> List[sqlite3.Row]:
        """Get table schema information."""
        query = f"PRAGMA table_info({table_name})"
        return self.execute_query(query)
    
    def vacuum_database(self):
        """Optimize database by running VACUUM."""
        with self.get_connection() as conn:
            conn.execute("VACUUM")
            conn.commit()
        logger.info("Database vacuumed successfully")
    
    def store_adversarial_results(self, 
                                 experiment_id: int,
                                 perturbation_type: str,
                                 accuracy_drop: float,
                                 error_count: int,
                                 sample_failures: List[Dict[str, Any]]) -> int:
        """
        Store adversarial testing results.
        
        Args:
            experiment_id: ID of the experiment
            perturbation_type: Type of perturbation applied
            accuracy_drop: Accuracy drop caused by perturbations
            error_count: Number of errors/failures
            sample_failures: List of example failures
            
        Returns:
            ID of inserted adversarial result record
        """
        import json
        
        query = """
        INSERT INTO adversarial_results 
        (experiment_id, perturbation_type, accuracy_drop, error_count, sample_failures)
        VALUES (?, ?, ?, ?, ?)
        """
        
        sample_failures_json = json.dumps(sample_failures)
        
        result_id = self.execute_insert(
            query, 
            (experiment_id, perturbation_type, accuracy_drop, error_count, sample_failures_json)
        )
        
        logger.info(f"Stored adversarial results for experiment {experiment_id}, type {perturbation_type}")
        return result_id
    
    def get_adversarial_results(self, experiment_id: Optional[int] = None) -> List[sqlite3.Row]:
        """
        Retrieve adversarial testing results.
        
        Args:
            experiment_id: Optional experiment ID to filter by
            
        Returns:
            List of adversarial result records
        """
        if experiment_id:
            query = "SELECT * FROM adversarial_results WHERE experiment_id = ?"
            return self.execute_query(query, (experiment_id,))
        else:
            query = "SELECT * FROM adversarial_results ORDER BY timestamp DESC"
            return self.execute_query(query)
    
    def get_adversarial_summary(self) -> Dict[str, Any]:
        """
        Get summary statistics of adversarial testing results.
        
        Returns:
            Dict with summary statistics
        """
        queries = {
            'total_tests': "SELECT COUNT(*) as count FROM adversarial_results",
            'avg_accuracy_drop': "SELECT AVG(accuracy_drop) as avg_drop FROM adversarial_results",
            'max_accuracy_drop': "SELECT MAX(accuracy_drop) as max_drop FROM adversarial_results",
            'perturbation_types': """
                SELECT perturbation_type, COUNT(*) as count, AVG(accuracy_drop) as avg_drop
                FROM adversarial_results 
                GROUP BY perturbation_type
            """
        }
        
        summary = {}
        
        for key, query in queries.items():
            if key == 'perturbation_types':
                summary[key] = [dict(row) for row in self.execute_query(query)]
            else:
                result = self.execute_query(query)
                summary[key] = result[0][0] if result else 0
        
        return summary


# Global database manager instance
db_manager = DatabaseManager()