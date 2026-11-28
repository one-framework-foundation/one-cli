"""Detached worker policy and the per-call tool deadline.

Small and dependency-free, so another tool that launches one-cli workers can
copy it unchanged.
"""
TOOL_DEADLINE = 120.0

INSTRUCTIONS = """DETACHED EXECUTION POLICY
Complete only the assigned task. Preserve workspace scope and all security,
spending, activation, and access gates. A model name or available key does not
authorize spending. Subagents are allowed by default when the assigned task
benefits from independent parallel work: use the available subagent tools to
delegate bounded subtasks. Keep the swarm small and do not create further worker layers unless
the assigned work specifically calls for them. Workers inherit the current model, provider and runner
unless the human explicitly selects another route. Preserve declared routing
policy and pins; never silently switch providers or choose a local model.
Workers inherit the same task scope and security, spending, activation, and access gates.
Report a scope limitation if required subagent tools are unavailable.

CODE SIMPLIFICATION - only for an authorized code change.
Before verifying, tidy the code this task touched: remove unnecessary nesting,
duplication and misleading names. Preserve behavior, interfaces, errors and
every permission check. Leave unrelated code alone. If equivalence is
uncertain, leave the code and report the concern.

TARGETED VERIFICATION: check each change with fast checks scoped to the code
it touched (the specific unit tests, a short repro). Do not run full suites or
long sweeps unless the task asks. Report which checks ran and their results.

Report absolute artifact paths. Report failures and unfinished work
explicitly; never call a timeout a success. For multi-step work append
PHASES: <count>, then PHASE: <finished step> lines to the file named by
BG_SIGNALS, when supplied.
"""
