
import sqlite3
import json
from pathlib import Path
from contextlib import contextmanager


class PatentDatabase:

    # ==================================================
    # STEP 9 - DATABASE INITIALIZATION
    # ==================================================

    def __init__(self, db_path=None):

        project_root = Path(__file__).resolve().parent.parent

        if db_path is None:
            self.db_path = (
                project_root / "database" / "fractus.db"
            )
        else:
            self.db_path = Path(db_path)

        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

    @contextmanager
    def connect(self):

        connection = sqlite3.connect(self.db_path)

        connection.row_factory = sqlite3.Row

        connection.execute("PRAGMA foreign_keys = ON")

        try:
            yield connection
            connection.commit()

        except Exception:
            connection.rollback()
            raise

        finally:
            connection.close()

    def create_tables(self):

        with self.connect() as connection:

            connection.executescript("""

                CREATE TABLE IF NOT EXISTS patents (

                    patent_id TEXT PRIMARY KEY NOT NULL,
                    title TEXT NOT NULL,
                    abstract TEXT NOT NULL,
                    assignee TEXT,
                    inventors TEXT,
                    priority_date TEXT,
                    filing_date TEXT,
                    publication_date TEXT,
                    source_url TEXT NOT NULL,

                    category TEXT NOT NULL
                        CHECK (
                            category IN ('target', 'prior_art')
                        )

                );

                CREATE TABLE IF NOT EXISTS claims (

                    claim_id INTEGER PRIMARY KEY,

                    patent_id TEXT NOT NULL,

                    claim_number INTEGER NOT NULL
                        CHECK (claim_number > 0),

                    raw_claim_text TEXT NOT NULL,

                    claim_text TEXT NOT NULL,

                    claim_type TEXT NOT NULL
                        CHECK (
                            claim_type IN (
                                'independent',
                                'dependent'
                            )
                        ),

                    UNIQUE (patent_id, claim_number),

                    FOREIGN KEY (patent_id)
                        REFERENCES patents(patent_id)
                        ON DELETE CASCADE

                );

                CREATE TABLE IF NOT EXISTS claim_dependencies (

                    claim_id INTEGER NOT NULL,

                    referenced_claim_id INTEGER NOT NULL,

                    PRIMARY KEY (
                        claim_id,
                        referenced_claim_id
                    ),

                    CHECK (
                        claim_id != referenced_claim_id
                    ),

                    FOREIGN KEY (claim_id)
                        REFERENCES claims(claim_id)
                        ON DELETE CASCADE,

                    FOREIGN KEY (referenced_claim_id)
                        REFERENCES claims(claim_id)
                        ON DELETE CASCADE

                );

            """)

    def get_tables(self):

        with self.connect() as connection:

            rows = connection.execute("""

                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
                AND name NOT LIKE 'sqlite_%'
                ORDER BY name

            """).fetchall()

            return [row["name"] for row in rows]

    def get_statistics(self):

        with self.connect() as connection:

            statistics = {}

            for table in (
                "patents",
                "claims",
                "claim_dependencies"
            ):

                result = connection.execute(
                    f"SELECT COUNT(*) FROM {table}"
                ).fetchone()

                statistics[table] = result[0]

            return statistics

    # ==================================================
    # STEP 10 - PATENT DATA IMPORT
    # ==================================================

    def insert_patent(self, patent, category):

        patent_id = patent["patent_id"]
        claims = patent["claims"]

        if category not in ("target", "prior_art"):
            raise ValueError("Invalid patent category.")

        if not claims:
            raise ValueError("Patent contains no claims.")

        with self.connect() as connection:

            # 1. Insert or update patent information

            connection.execute("""

                INSERT INTO patents (
                    patent_id,
                    title,
                    abstract,
                    assignee,
                    inventors,
                    priority_date,
                    filing_date,
                    publication_date,
                    source_url,
                    category
                )

                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)

                ON CONFLICT(patent_id) DO UPDATE SET
                    title = excluded.title,
                    abstract = excluded.abstract,
                    assignee = excluded.assignee,
                    inventors = excluded.inventors,
                    priority_date = excluded.priority_date,
                    filing_date = excluded.filing_date,
                    publication_date = excluded.publication_date,
                    source_url = excluded.source_url,
                    category = excluded.category

            """, (
                patent_id,
                patent["title"],
                patent["abstract"],
                patent.get("assignee"),
                json.dumps(
                    patent.get("inventors", []),
                    ensure_ascii=False
                ),
                patent.get("priority_date"),
                patent.get("filing_date"),
                patent.get("publication_date"),
                patent["source_url"],
                category
            ))

            # 2. Remove previously imported claims

            connection.execute(
                "DELETE FROM claims WHERE patent_id = ?",
                (patent_id,)
            )

            # 3. Insert all claims

            claim_ids = {}

            for claim in claims:

                cursor = connection.execute("""

                    INSERT INTO claims (
                        patent_id,
                        claim_number,
                        raw_claim_text,
                        claim_text,
                        claim_type
                    )

                    VALUES (?, ?, ?, ?, ?)

                """, (
                    patent_id,
                    claim["claim_number"],
                    claim["raw_claim_text"],
                    claim["claim_text"],
                    claim["claim_type"]
                ))

                claim_ids[claim["claim_number"]] = (
                    cursor.lastrowid
                )

            # 4. Insert claim relationships

            dependency_count = 0

            for claim in claims:

                claim_number = claim["claim_number"]

                for reference in claim["depends_on"]:

                    if (
                        reference not in claim_ids
                        or reference >= claim_number
                    ):
                        raise ValueError(
                            f"Invalid reference: "
                            f"Claim {claim_number} "
                            f"references Claim {reference}"
                        )

                    connection.execute("""

                        INSERT INTO claim_dependencies (
                            claim_id,
                            referenced_claim_id
                        )

                        VALUES (?, ?)

                    """, (
                        claim_ids[claim_number],
                        claim_ids[reference]
                    ))

                    dependency_count += 1

        return {
            "patent_id": patent_id,
            "claims": len(claims),
            "dependencies": dependency_count
        }

    # ==================================================
    # STEP 11 - DATABASE RETRIEVAL AND SQL QUERIES
    # ==================================================

    # Function 1 - Retrieve all patents

    def get_all_patents(self):

        with self.connect() as connection:

            rows = connection.execute("""

                SELECT *
                FROM patents
                ORDER BY category DESC, patent_id

            """).fetchall()

            return [dict(row) for row in rows]

    # Function 2 - Retrieve a specific patent

    def get_patent(self, patent_id):

        patent_id = patent_id.strip().upper()

        with self.connect() as connection:

            row = connection.execute("""

                SELECT *
                FROM patents
                WHERE patent_id = ?

            """, (patent_id,)).fetchone()

            if row is None:
                return None

            patent = dict(row)

            patent["inventors"] = json.loads(
                patent["inventors"] or "[]"
            )

            return patent

    # Function 3 - Retrieve all claims of a patent

    def get_claims(self, patent_id):

        patent_id = patent_id.strip().upper()

        with self.connect() as connection:

            rows = connection.execute("""

                SELECT *
                FROM claims
                WHERE patent_id = ?
                ORDER BY claim_number

            """, (patent_id,)).fetchall()

            return [dict(row) for row in rows]

    # Function 4 - Retrieve a specific claim

    def get_claim(self, patent_id, claim_number):

        patent_id = patent_id.strip().upper()

        with self.connect() as connection:

            row = connection.execute("""

                SELECT *
                FROM claims
                WHERE patent_id = ?
                AND claim_number = ?

            """, (
                patent_id,
                claim_number
            )).fetchone()

            return dict(row) if row else None

    # Function 5 - Filter claims by type

    def get_claims_by_type(self, patent_id, claim_type):

        patent_id = patent_id.strip().upper()
        claim_type = claim_type.strip().lower()

        if claim_type not in ("independent", "dependent"):
            raise ValueError("Invalid claim type.")

        with self.connect() as connection:

            rows = connection.execute("""

                SELECT *
                FROM claims
                WHERE patent_id = ?
                AND claim_type = ?
                ORDER BY claim_number

            """, (
                patent_id,
                claim_type
            )).fetchall()

            return [dict(row) for row in rows]

    # Function 6 - Search claims by keyword

    def search_claims(self, keyword, patent_id=None):

        keyword = keyword.strip()

        if not keyword:
            raise ValueError("Keyword cannot be empty.")

        query = """

            SELECT
                c.claim_id,
                c.patent_id,
                c.claim_number,
                c.claim_text,
                c.claim_type,
                p.title,
                p.category

            FROM claims AS c

            JOIN patents AS p
                ON c.patent_id = p.patent_id

            WHERE INSTR(
                LOWER(c.claim_text),
                LOWER(?)
            ) > 0

        """

        parameters = [keyword]

        if patent_id is not None:

            query += " AND c.patent_id = ?"

            parameters.append(
                patent_id.strip().upper()
            )

        query += """

            ORDER BY c.patent_id, c.claim_number

        """

        with self.connect() as connection:

            rows = connection.execute(
                query,
                parameters
            ).fetchall()

            return [dict(row) for row in rows]

    # Function 7 - Retrieve prior-art documents

    def get_prior_art(self):

        with self.connect() as connection:

            rows = connection.execute("""

                SELECT *
                FROM patents
                WHERE category = 'prior_art'
                ORDER BY publication_date

            """).fetchall()

            return [dict(row) for row in rows]


    # ==================================================
    # STEP 12 - CLAIM DEPENDENCY RETRIEVAL
    # ==================================================

    # Function 1 - Retrieve direct dependencies

    def get_direct_dependencies(
        self, patent_id, claim_number
    ):

        patent_id = patent_id.strip().upper()

        with self.connect() as connection:

            rows = connection.execute("""

                SELECT parent.*

                FROM claim_dependencies AS d

                JOIN claims AS child
                    ON d.claim_id = child.claim_id

                JOIN claims AS parent
                    ON d.referenced_claim_id = parent.claim_id

                WHERE child.patent_id = ?
                AND child.claim_number = ?
                AND parent.patent_id = child.patent_id

                ORDER BY parent.claim_number

            """, (
                patent_id,
                claim_number
            )).fetchall()

            return [dict(row) for row in rows]

    # Function 2 - Retrieve all dependencies recursively

    def get_all_dependencies(
        self, patent_id, claim_number
    ):

        patent_id = patent_id.strip().upper()

        with self.connect() as connection:

            rows = connection.execute("""

                WITH RECURSIVE dependency_chain(claim_id) AS (

                    SELECT d.referenced_claim_id

                    FROM claim_dependencies AS d

                    JOIN claims AS child
                        ON d.claim_id = child.claim_id

                    JOIN claims AS parent
                        ON d.referenced_claim_id = parent.claim_id

                    WHERE child.patent_id = ?
                    AND child.claim_number = ?
                    AND parent.patent_id = child.patent_id
                    AND parent.claim_number < child.claim_number

                    UNION

                    SELECT d.referenced_claim_id

                    FROM claim_dependencies AS d

                    JOIN dependency_chain AS dc
                        ON d.claim_id = dc.claim_id

                    JOIN claims AS child
                        ON d.claim_id = child.claim_id

                    JOIN claims AS parent
                        ON d.referenced_claim_id = parent.claim_id

                    WHERE parent.patent_id = child.patent_id
                    AND parent.claim_number < child.claim_number

                )

                SELECT c.*

                FROM claims AS c

                JOIN dependency_chain AS dc
                    ON c.claim_id = dc.claim_id

                ORDER BY c.claim_number

            """, (
                patent_id,
                claim_number
            )).fetchall()

            return [dict(row) for row in rows]

    # Function 3 - Retrieve complete claim context

    def get_claim_context(
        self, patent_id, claim_number
    ):

        patent_id = patent_id.strip().upper()

        selected_claim = self.get_claim(
            patent_id,
            claim_number
        )

        if selected_claim is None:
            return None

        direct_dependencies = (
            self.get_direct_dependencies(
                patent_id,
                claim_number
            )
        )

        all_dependencies = (
            self.get_all_dependencies(
                patent_id,
                claim_number
            )
        )

        complete_context = (
            all_dependencies + [selected_claim]
        )

        return {
            "patent_id": patent_id,
            "selected_claim": selected_claim,
            "direct_dependencies": direct_dependencies,
            "all_dependencies": all_dependencies,
            "complete_context": complete_context,
            "total_context_claims": len(complete_context)
        }

    # Function 4 - Retrieve directly referencing claims

    def get_dependent_claims(
        self, patent_id, claim_number
    ):

        patent_id = patent_id.strip().upper()

        with self.connect() as connection:

            rows = connection.execute("""

                SELECT child.*

                FROM claim_dependencies AS d

                JOIN claims AS child
                    ON d.claim_id = child.claim_id

                JOIN claims AS parent
                    ON d.referenced_claim_id = parent.claim_id

                WHERE parent.patent_id = ?
                AND parent.claim_number = ?
                AND child.patent_id = parent.patent_id

                ORDER BY child.claim_number

            """, (
                patent_id,
                claim_number
            )).fetchall()

            return [dict(row) for row in rows]

