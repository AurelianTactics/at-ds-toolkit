# The role's grants are the barrier; job rules are the second line

The training pipeline reads real data from source tables in an account it shares with others. A careless edit, by the user or by an agent, to the code, a pull's SQL or a settings file must never change a source table, and must never write outside the data science database. What makes that so is the role the pipeline runs as: a dedicated role that holds only USAGE and SELECT on the source side and may create only in one schema of the data science database. Every check the toolkit makes itself is a job rule: a second line that stops a mistake early, with one line that names it, and never the reason a job is safe. We chose this over trusting the toolkit's own checks, which any Python in a project's `functions.py` or an edit to the checks gets round, and over an SQL rule that claims to be complete, which cannot be built: a select can call a function that changes something.

## Consequences

- A pull is one select. The SQL rule is a list of what is allowed, so it refuses some harmless SQL, and it cannot see a side effect inside a function a select calls. It runs before a job is submitted and again inside the job.
- Every table in a pull's SQL is named in full, as `DATABASE.SCHEMA.TABLE`, and is in the source database the project settings name or in the data science database. Reading another database is a change to the project settings and to the grants, not to the code.
- A job refuses to start when its role, its database or its schema is not the one expected, or when a secondary role is active. The connection file and the project settings must name the same data science database.
- Before a job that writes or replaces a kept table, or registers a model, the submit command prints the role and the tables read and written and waits for the user to type a name. A job that keeps no table asks nothing, so that the prompt is read when it matters.
- A table is replaced only by the settings file its table stamp names, and only when that settings file says `overwrite: true`. No script of the toolkit drops a table.
- The job rules run in the submit command and in the job entry, always. The hooks and CI are extras: the toolkit is also used as a copy inside a repo that may have neither.
- The typed approval does not stop an agent that can type into a terminal. Where an agent can be made to ask before a command, that is set up beside the prompt, not in place of it.
- A project's `functions.py` may import only a short list of packages. It is still any Python, which is why the grants and not this rule are the barrier.
- The register stage loads the model file an experiment of the pipeline wrote, with pickle. A careless edit cannot make that file harmful, so it is left as it is.
