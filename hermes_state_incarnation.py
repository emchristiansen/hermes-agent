"""Producer lifecycle identities, independent of restorable integer counters.

These are random 256-bit opaque identities, not authorization credentials. Install
only at the schema boundary, after additive columns exist. Never stamp old rows:
NULL means that the historical lifecycle was not produced by this contract.
"""


def install_session_incarnations(cursor):
    """Mint with a genuine creation/advance, in its existing SQLite transaction."""
    cursor.execute('CREATE VIEW IF NOT EXISTS lifecycle_identity_contract AS SELECT 1 AS version')
    cursor.execute('''CREATE TRIGGER IF NOT EXISTS sessions_incarnation_advance
        AFTER UPDATE OF runtime_generation ON sessions
        WHEN NEW.runtime_generation != OLD.runtime_generation
        BEGIN
          UPDATE sessions SET runtime_incarnation=lower(hex(randomblob(32))),
            runtime_terminal_incarnation=NULL WHERE id=NEW.id;
        END''')
    cursor.execute('''CREATE TRIGGER IF NOT EXISTS sessions_incarnation_reopen
        AFTER UPDATE OF ended_at ON sessions
        WHEN OLD.ended_at IS NOT NULL AND NEW.ended_at IS NULL
          AND NEW.runtime_generation = OLD.runtime_generation
        BEGIN
          UPDATE sessions SET runtime_incarnation=CASE WHEN EXISTS (
              SELECT 1 FROM session_admissions WHERE status='started'
                AND generation=NEW.runtime_generation
                AND generation_incarnation=NEW.runtime_incarnation)
            THEN NEW.runtime_incarnation ELSE lower(hex(randomblob(32))) END,
            runtime_terminal_incarnation=NULL WHERE id=NEW.id;
        END''')


def copy_runtime_incarnation(conn, source, target):
    """Physical transcript reassignment is the SAME logical execution, not an advance."""
    conn.execute('''UPDATE sessions SET runtime_incarnation=(
        SELECT runtime_incarnation FROM sessions WHERE id=?) WHERE id=?''', (source, target))


def session_incarnation(db, session_id):
    """Supported no-write acquisition/read contract; legacy identity is explicitly None."""
    with db._read_ctx() as conn:
        row = conn.execute('SELECT runtime_generation,runtime_incarnation,runtime_terminal_incarnation FROM sessions WHERE id=?',
                           (session_id,)).fetchone()
        return None if row is None else {'version': 1, 'generation': row[0], 'incarnation': row[1],
                                        'terminal_incarnation': row[2]}
