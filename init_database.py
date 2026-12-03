
import sqlite3

from src.patent_database import PatentDatabase


def main():

    print("=" * 60)
    print("FRACTUS - Database Initialization")
    print("=" * 60)

    database = PatentDatabase()

    try:

        database.create_tables()

        print("\nDatabase created or opened successfully.")

        print(f"Database location: {database.db_path}")

        print("\n" + "=" * 60)
        print("DATABASE TABLES")
        print("=" * 60)

        tables = database.get_tables()

        for table in tables:
            print(f" - {table}")

        expected_tables = {
            "patents",
            "claims",
            "claim_dependencies"
        }

        if expected_tables.issubset(set(tables)):
            print("\nTable creation: PASSED")
        else:
            print("\nTable creation: FAILED")
            return

        print("\n" + "=" * 60)
        print("DATABASE STATISTICS")
        print("=" * 60)

        statistics = database.get_statistics()

        print(f"Total patents: {statistics['patents']}")

        print(f"Total claims: {statistics['claims']}")

        print(
            "Total claim dependencies: "
            f"{statistics['claim_dependencies']}"
        )

        print("\nDatabase initialization: SUCCESS")

    except (sqlite3.Error, OSError) as error:

        print(f"\nDatabase error: {error}")


if __name__ == "__main__":
    main()
