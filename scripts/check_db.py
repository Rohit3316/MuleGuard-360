from muleguard.database.connection import check_connection


def main():
    try:
        database, user = check_connection()

        print("PostgreSQL connection successful!")
        print(f"Database : {database}")
        print(f"User     : {user}")

    except Exception as error:
        print("Database connection failed!")
        print(error)


if __name__ == "__main__":
    main()
