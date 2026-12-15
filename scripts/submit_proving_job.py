"""Submit the proving job to Snowflake, as two jobs one after the other, and print what each job printed.

    uv run python scripts/submit_proving_job.py --database DB --schema SCHEMA --compute-pool POOL
        [--runtime 3.1] [--connection NAME]

Run on the owner's machine, from the repo root. It connects with the owner's
own Snowflake connection file (the connection named by ``--connection``, or
the default one), so no account name and no credential is in the repo.

Each job is the folder scripts/proving_job/, submitted as a directory with
the toolkit uploaded as an import, on the runtime named by ``--runtime``,
3.1 unless the owner gives another, and on the compute pool named. The
first job checks facts 1, 2, 3 and 5 and logs a run named
``PROVING_JOB_RUN_<start time>``; the second, submitted when the first has
ended, reads a file of that run back (fact 4). The script waits for each
job, prints its log, and ends with the line of each fact.

The job's payload is uploaded to the stage ``PROVING_JOB_STAGE`` in the
database and schema named, which is created when it is missing. The steps,
and how to remove what the job creates, are in docs/pipeline/proving-job.md.
"""

import argparse
import time
from pathlib import Path

from snowflake.ml import jobs
from snowflake.snowpark import Session

import at_ds_toolkit

# Every table, run, experiment and stage the proving job creates starts with this prefix.
PREFIX = "PROVING_JOB"
# The stage each job's payload is uploaded to, in the database and schema named.
STAGE = f"{PREFIX}_STAGE"
# The runtime each job names, unless the owner gives another: Snowflake Container Runtime 3.1 (ADR 0002).
RUNTIME = "3.1"
# The folder submitted as each job, and the script in it that the job runs.
JOB_DIR = Path(__file__).parent / "proving_job"
ENTRYPOINT = "proving_job.py"
# The two parts, submitted as two jobs, the second when the first has ended.
PARTS = ["first", "second"]


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the database, schema, compute pool, runtime and connection from the command line."""
    parser = argparse.ArgumentParser(description="Submit the proving job to Snowflake.")
    parser.add_argument("--database", required=True, help="the database the job works in")
    parser.add_argument("--schema", required=True, help="the schema the job works in")
    parser.add_argument("--compute-pool", required=True, help="the compute pool the job runs on")
    parser.add_argument("--runtime", default=RUNTIME, help=f"the runtime the job names (default {RUNTIME})")
    parser.add_argument("--connection", default=None, help="the connection of the connection file to use")
    return parser.parse_args(argv)


def run_name_now() -> str:
    """Return the name of the run the first job logs: the prefix, ``RUN`` and the time now, as ``YYYYMMDD_HHMMSS``."""
    return f"{PREFIX}_RUN_{time.strftime('%Y%m%d_%H%M%S')}"


def fact_lines(log: str) -> list[str]:
    """Return the lines of a job's log that are the line of a fact, in order."""
    return [line for line in log.splitlines() if line.startswith("Fact ")]


def connect(connection: str | None) -> Session:
    """Return a session from the owner's connection file: the connection named, or the default one."""
    if connection is None:
        return Session.builder.create()
    return Session.builder.config("connection_name", connection).create()


def submit_part(session: Session, arguments: argparse.Namespace, part: str, run_name: str) -> jobs.MLJob:
    """Submit one part of the proving job and return the job.

    The folder scripts/proving_job/ is the job's directory; the toolkit is
    uploaded as an import, and the runtime is named. The job is named
    ``PROVING_JOB_FIRST`` or ``PROVING_JOB_SECOND``, to which Snowflake adds
    a unique suffix.
    """
    return jobs.submit_directory(
        str(JOB_DIR),
        arguments.compute_pool,
        entrypoint=ENTRYPOINT,
        stage_name=STAGE,
        args=[part, "--database", arguments.database, "--schema", arguments.schema, "--run-name", run_name],
        session=session,
        database=arguments.database,
        schema=arguments.schema,
        imports=[at_ds_toolkit],
        runtime_environment=arguments.runtime,
        name=f"{PREFIX}_{part.upper()}",
    )


def main(argv: list[str] | None = None) -> None:
    """Submit the two parts of the proving job, wait for each, print its log, and end with the line of each fact."""
    arguments = parse_arguments(argv)
    session = connect(arguments.connection)
    session.use_database(arguments.database)
    session.use_schema(arguments.schema)
    run_name = run_name_now()
    lines = []
    for part in PARTS:
        job = submit_part(session, arguments, part, run_name)
        print(f"Submitted the {part} part as job {job.id} on runtime {arguments.runtime}; waiting for it to end.")
        status = job.wait()
        log = job.get_logs()
        print(log)
        print(f"Job {job.id} ended with status {status}.")
        lines += fact_lines(log)
    print("\nThe facts:")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
