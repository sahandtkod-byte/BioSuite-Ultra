MCP Quickstart
==============

BioSuite Ultra ships an MCP (Model Context Protocol) server over stdio. It lets
an external agent — a desktop assistant, an IDE assistant, a script — discover
the reviewed capability catalog, inspect exact JSON Schemas and run analyses
with validated arguments, without writing Python.

The server is a pure gateway: no model, no API key, no shell. Every call runs a
curated BioSuite function in this process.

Install and check
-----------------

.. code-block:: bash

   pip install biosuite-ultra==7.1.0
   biosuite --version
   biosuite tools sequence      # search the catalog from a terminal
   biosuite mcp                 # serve MCP on stdin/stdout

``biosuite tools`` prints one row per match with its invocation mode and safety
class; ``biosuite tools describe sequence.gc_content`` prints the full JSON
Schema for one capability.

The four job tools (``job_submit``, ``job_status``, ``job_result``,
``job_cancel``) need the API extra:

.. code-block:: bash

   pip install "biosuite-ultra[api]"

Without it, discovery and synchronous calls keep working; the job tools answer
with a structured ``JOB_NOT_FOUND`` ("no job service configured") instead of
taking the server down.

Client configuration
--------------------

Add the server to the MCP client's ``mcpServers`` configuration (the JSON file
the client reads at startup), for example:

.. code-block:: json

   {
     "mcpServers": {
       "biosuite": {
         "command": "python",
         "args": ["-m", "biosuite.mcp"]
       }
     }
   }

``python -m biosuite.mcp`` and ``biosuite mcp`` start the same server.

``BIOSUITE_AGENT_TOKEN`` is an optional, fail-closed gate for hand-written
JSON-RPC clients that can add ``params.token`` to their ``initialize`` request;
a wrong or short token is refused and a short token stops the server at
startup. Standard MCP clients — including the official Python SDK — cannot send
that non-standard field, so leave the variable unset for them: a stdio server
is already reachable only by the process that spawned it. The REST surface uses
the API key and scoped keys for remote callers instead.

Protocol
--------

Transport is newline-delimited JSON-RPC 2.0 on stdin/stdout; diagnostics go to
stderr only. Supported revisions are ``2025-06-18``, ``2025-03-26`` and
``2024-11-05``; the server answers with the revision the client asked for and
with the newest one otherwise.

Methods
~~~~~~~

``initialize``, ``ping``, ``tools/list``, ``tools/call``, ``resources/list``,
``resources/read``.

``tools/list`` returns twelve tools: the four curated sequence tools
(``sequence.gc_content``, ``sequence.reverse_complement``,
``sequence.translate``, ``sequence.sequence_stats``) with their exact schemas,
plus eight gateway tools — ``search_capabilities``, ``describe_capability``,
``invoke_capability``, ``job_submit``, ``job_status``, ``job_result``,
``job_cancel`` and ``gateway_health``. Every catalogued capability is reachable
through ``invoke_capability`` by its id and arguments, so a client can work
from the four pinned tools and discover the rest at runtime.

Of the 341 catalogued ids, 306 are invocable (225 synchronous, 81 job-capable)
and 35 are ``unsupported`` with a written reason. By availability the matrix is
232 ``ready``, 62 ``requires-engine``, 12 ``network-required``, 27 ``unsafe``
and 8 ``blocked``; a capability in the last four groups still answers — with
``ENGINE_UNAVAILABLE``, ``NETWORK_DISABLED`` or ``SAFETY_REFUSED`` — rather
than vanishing from the catalog.

Resources
~~~~~~~~~

``biosuite://catalog/manifest`` (the deterministic capability manifest),
``biosuite://agent/descriptors`` (schema and safety metadata for all 341 ids)
and ``biosuite://health``.

Example session
~~~~~~~~~~~~~~~

.. code-block:: text

   -> {"jsonrpc":"2.0","id":1,"method":"initialize",
       "params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"demo","version":"1"}}}
   <- {"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-06-18",
       "capabilities":{"tools":{"listChanged":false},"resources":{"subscribe":false,"listChanged":false}},
       "serverInfo":{"name":"biosuite-ultra","version":"7.1.0"}}}
   -> {"jsonrpc":"2.0","id":2,"method":"tools/call",
       "params":{"name":"sequence.gc_content","arguments":{"seq":"ATCGATCG"}}}
   <- {"jsonrpc":"2.0","id":2,"result":{"content":[{"type":"text","text":
       "{\"capability_id\": \"sequence.gc_content\", \"elapsed_ms\": 0.586,
         \"engine\": \"builtin\", \"result\": 50.0, \"safety_class\": \"read_only\"}"}],
       "structuredContent":{"capability_id":"sequence.gc_content","result":50.0,
       "safety_class":"read_only","engine":"builtin","elapsed_ms":0.586},"isError":false}}

Errors
~~~~~~

Application failures are JSON-RPC errors with ``code: -32000`` and a stable
``data.code_id``; the request-level codes ``-32700``/``-32600``/``-32601``/
``-32602`` are used only when the request could not be dispatched. Codes never
change meaning:

``UNKNOWN_CAPABILITY``, ``INVALID_ARGUMENTS``, ``CAPABILITY_UNSUPPORTED``,
``SAFETY_REFUSED``, ``PATH_NOT_ALLOWED``, ``NETWORK_DISABLED``,
``ENGINE_UNAVAILABLE``, ``TIMEOUT``, ``PAYLOAD_TOO_LARGE``,
``RESULT_TOO_LARGE``, ``RESULT_NOT_SERIALIZABLE``, ``EXECUTION_ERROR``,
``UNAUTHORIZED``, ``FORBIDDEN``, ``AUTH_NOT_CONFIGURED``, ``JOB_NOT_FOUND``,
``JOB_NOT_CANCELLABLE``, ``IDEMPOTENCY_CONFLICT``, ``QUEUE_FULL``,
``RATE_LIMITED``, ``INTERNAL``.

Same capabilities over REST
---------------------------

``POST /agent/v1/invoke`` runs one capability; ``GET /agent/v1/tools``
searches the catalog; ``GET /agent/v1/tools/{capability_id}`` returns one
descriptor; ``GET /agent/v1/health`` is a liveness probe; ``POST
/agent/v1/jobs`` submits a long analysis and ``GET /agent/v1/jobs/{id}``, its
``/result`` and ``POST /agent/v1/jobs/{id}/cancel`` manage it. The routes use
the same ``X-API-Key`` as the rest of the API, and the legacy ``/api/v1``
surface is unchanged.

Same capabilities on the command line
-------------------------------------

.. code-block:: bash

   biosuite invoke sequence.gc_content '{"seq":"ATCGATCG"}'
   biosuite invoke sequence.gc_content -            # arguments from stdin
   biosuite tools describe sequence.gc_content

Safety
------

* Only catalogued capabilities run; anything else is ``UNKNOWN_CAPABILITY``.
* Arguments are validated against the published JSON Schema before the call.
* File paths must resolve inside the sandbox (``BIOSUITE_AGENT_SANDBOX``, the
  current directory by default); ``..`` and absolute escapes are
  ``PATH_NOT_ALLOWED``.
* Network access is refused unless the deployment enables it; tools that need
  a local binary report ``ENGINE_UNAVAILABLE`` instead of falling back.
* Results that exceed the payload limit are refused, not truncated.
