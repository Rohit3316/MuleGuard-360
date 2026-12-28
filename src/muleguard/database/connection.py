import psycopg

from muleguard.config import settings


def get_connection():
    """
    Establish a PostgreSQL connection.
    """
    return psycopg.connect(settings.database_url)


def check_connection():
    """
    Verify the database connection.
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT current_database(), current_user;
            """)

            return cur.fetchone()
