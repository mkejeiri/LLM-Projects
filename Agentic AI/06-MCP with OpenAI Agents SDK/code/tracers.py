# tracers.py — teach the Agents SDK to write each trader's activity to our database
#
# WHAT IS THIS FILE?
# The OpenAI Agents SDK already traces everything to platform.openai.com. That is
# excellent for debugging but useless for a dashboard: it is someone else's web
# page, and we cannot query it. This file plugs into the same tracing stream and
# writes a copy of every event into our own SQLite `logs` table, which is what
# the dashboard reads to show "what is Warren doing right now".
#
# THE PROBLEM IT SOLVES
# Four traders run concurrently (asyncio.gather in trading_floor.py). Every span
# the SDK emits — LLM generation, tool call, MCP server call — arrives on one
# shared stream with no "which trader was this?" field. We need to attribute
# each event to a trader before writing it.
#
# THE TRICK
# Trace IDs are ours to choose, as long as they look like `trace_<32 chars>`. So
# we smuggle the trader's name into the ID itself: `trace_warren0a7f3b...`. Every
# span inherits its trace's ID, so the name can be recovered from any event by
# splitting the string. A hack, yes, but a contained one, and it means no global
# state and no context variables threaded through the whole call tree.

from agents import TracingProcessor, Trace, Span
from database import write_log
import secrets
import string

# Lowercase letters and digits only. Trace IDs are matched against a restricted
# character set by the SDK, so no uppercase and no punctuation.
ALPHANUM = string.ascii_lowercase + string.digits


def make_trace_id(tag: str) -> str:
    """Build a trace ID with the trader's name hidden inside it.

    Returns a string of the form 'trace_<tag>0<random>', where everything after
    'trace_' is exactly 32 characters.

    The '0' is a separator: names are lowercase letters, so the first '0' marks
    where the name ends and the random padding begins. Random padding is what
    keeps two runs of the same trader from colliding.

        make_trace_id("warren") -> "trace_warren0k3p9xq2m8vn4rt7wz1cy5hb"
                                          ^^^^^^ ^ ^^^^^^^^^^^^^^^^^^^^^
                                          name   sep  random padding
    """
    tag += "0"
    pad_len = 32 - len(tag)
    random_suffix = "".join(secrets.choice(ALPHANUM) for _ in range(pad_len))
    return f"trace_{tag}{random_suffix}"


class LogTracer(TracingProcessor):
    """A trace processor that mirrors SDK tracing into our `logs` table.

    Register it once per process with `add_trace_processor(LogTracer())`. From
    then on the SDK calls these methods for every trace and span it produces,
    including spans from agents-as-tools and from MCP server calls.
    """

    def get_name(self, trace_or_span: Trace | Span) -> str | None:
        """Recover the trader's name from a trace or span ID.

        Returns None when the ID was not minted by make_trace_id — that is how
        we ignore traces from the notebook or from anything else running in the
        same process, rather than writing junk rows to the database.
        """
        trace_id = trace_or_span.trace_id
        name = trace_id.split("_")[1]
        if "0" in name:
            return name.split("0")[0]
        else:
            return None

    def on_trace_start(self, trace) -> None:
        name = self.get_name(trace)
        if name:
            write_log(name, "trace", f"Started: {trace.name}")

    def on_trace_end(self, trace) -> None:
        name = self.get_name(trace)
        if name:
            write_log(name, "trace", f"Ended: {trace.name}")

    def on_span_start(self, span) -> None:
        """A span is one step: an LLM generation, a tool call, an MCP call.

        span_data varies by span type, so every attribute is probed with hasattr
        before use. `.server` only exists on MCP spans, `.name` only on some —
        reading them blindly would crash the tracer and take the run with it.
        """
        name = self.get_name(span)
        type = span.span_data.type if span.span_data else "span"
        if name:
            message = "Started"
            if span.span_data:
                if span.span_data.type:
                    message += f" {span.span_data.type}"
                if hasattr(span.span_data, "name") and span.span_data.name:
                    message += f" {span.span_data.name}"
                if hasattr(span.span_data, "server") and span.span_data.server:
                    message += f" {span.span_data.server}"
            if span.error:
                message += f" {span.error}"
            write_log(name, type, message)

    def on_span_end(self, span) -> None:
        """Same shape as on_span_start. Pairs of rows let the dashboard show
        a step as in-progress and then finished."""
        name = self.get_name(span)
        type = span.span_data.type if span.span_data else "span"
        if name:
            message = "Ended"
            if span.span_data:
                if span.span_data.type:
                    message += f" {span.span_data.type}"
                if hasattr(span.span_data, "name") and span.span_data.name:
                    message += f" {span.span_data.name}"
                if hasattr(span.span_data, "server") and span.span_data.server:
                    message += f" {span.span_data.server}"
            if span.error:
                message += f" {span.error}"
            write_log(name, type, message)

    def force_flush(self) -> None:
        # Nothing is buffered: write_log commits on every call. If you batched
        # writes for performance, this is where you would drain the batch.
        pass

    def shutdown(self) -> None:
        # Nothing to close: each write_log opens and closes its own connection.
        pass
