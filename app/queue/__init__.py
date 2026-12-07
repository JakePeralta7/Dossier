"""Queue tasks and worker settings.

``app.queue.registry`` holds the task registry and ``app.queue.settings``
provides the arq ``WorkerSettings`` class. Task implementations land in M3; an
empty registry keeps the workers startable meanwhile.
"""
