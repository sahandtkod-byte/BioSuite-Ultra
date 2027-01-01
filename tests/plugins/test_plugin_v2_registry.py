"""Registration, query and invocation tests for the headless plugin registry."""
from __future__ import annotations

import json

import pytest

from biosuite.plugins import (
    API_VERSION,
    CAPABILITY_FAILED,
    CAPABILITY_NOT_FOUND,
    INVALID_ARGUMENTS,
    MANIFEST_INVALID,
    PLUGIN_LOAD_FAILED,
    CapabilityPlugin,
    PluginCapability,
    PluginError,
    PluginManifest,
    PluginRegistry,
)

ECHO_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
    "additionalProperties": False,
}
EMPTY_SCHEMA = {
    "type": "object",
    "properties": {},
    "required": [],
    "additionalProperties": False,
}
OBJECT_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
    "additionalProperties": False,
}


def _cap(capability_id, handler, schema):
    return PluginCapability(
        id=capability_id,
        title=f"{capability_id} capability",
        summary="Test capability.",
        input_schema=schema,
        output_schema=OBJECT_SCHEMA,
        handler=handler,
    )


class EchoPlugin(CapabilityPlugin):
    manifest = PluginManifest(
        name="demo",
        version="1.2.3",
        description="Demo plugin for registry tests.",
        author="BioSuite Ultra",
        capabilities=(
            _cap("echo", "echo", ECHO_SCHEMA),
            _cap("ping", "ping", EMPTY_SCHEMA),
            _cap("boom", "boom", EMPTY_SCHEMA),
            _cap("refuse", "refuse", EMPTY_SCHEMA),
        ),
        ui={"kind": "menu", "label": "Demo"},
        permissions={"network": True},
        dependencies=("numpy",),
    )

    def __init__(self, manifest=None):
        super().__init__(manifest)
        self.loaded = False
        self.unloaded = False

    def on_load(self):
        self.loaded = True

    def on_unload(self):
        self.unloaded = True

    def echo(self, text):
        return {"text": text}

    def ping(self):
        return {"pong": True}

    def boom(self):
        raise RuntimeError("kaboom")

    def refuse(self):
        raise PluginError(INVALID_ARGUMENTS, "not allowed")


def test_register_wires_capabilities_and_lifecycle_hooks():
    registry = PluginRegistry()
    plugin = EchoPlugin()
    manifest = registry.register(plugin)

    assert manifest is EchoPlugin.manifest
    assert plugin.loaded is True
    assert [d.id for d in registry.list_capabilities()] == [
        "plugin.demo.boom", "plugin.demo.echo", "plugin.demo.ping", "plugin.demo.refuse"]

    descriptor = registry.get_capability("plugin.demo.echo")
    assert descriptor.plugin == "demo"
    assert descriptor.plugin_version == "1.2.3"
    assert descriptor.local_id == "echo"
    assert descriptor.ui == {"kind": "menu", "label": "Demo"}
    assert descriptor.to_dict()["input_schema"] == ECHO_SCHEMA

    plugins = registry.list_plugins()
    assert plugins == [{
        "name": "demo", "version": "1.2.3", "api_version": API_VERSION,
        "description": "Demo plugin for registry tests.", "author": "BioSuite Ultra",
        "capabilities": ["plugin.demo.echo", "plugin.demo.ping", "plugin.demo.boom",
                         "plugin.demo.refuse"],
        "ui": {"kind": "menu", "label": "Demo"},
        "permissions": {"fs_scope": "none", "network": True, "subprocess": False},
        "dependencies": ["numpy"],
    }]

    central = registry.manifest()
    assert central["api_version"] == API_VERSION
    assert central["plugins"][0]["name"] == "demo"
    assert len(central["capabilities"]) == 4
    assert json.dumps(central)


def test_base_class_handlers_map_ids_to_bound_methods():
    plugin = EchoPlugin()
    handlers = plugin.handlers()
    assert set(handlers) == {"echo", "ping", "boom", "refuse"}
    assert handlers["echo"]("hi") == {"text": "hi"}


def test_base_class_manifest_argument_sets_instance_manifest():
    class Custom(CapabilityPlugin):
        def ping(self):
            return {"pong": True}

    manifest = PluginManifest(
        name="custom", version="0.1.0", description="Custom plugin.", author="BioSuite Ultra",
        capabilities=(_cap("ping", "ping", EMPTY_SCHEMA),),
    )
    plugin = Custom(manifest=manifest)
    assert plugin.manifest is manifest
    assert Custom().manifest is None


def test_base_class_lifecycle_hooks_default_to_no_ops():
    plugin = CapabilityPlugin()
    assert plugin.on_load() is None
    assert plugin.on_unload() is None


def test_base_class_lifecycle_hooks_default_to_no_ops():
    plugin = CapabilityPlugin()
    assert plugin.on_load() is None
    assert plugin.on_unload() is None


def test_register_rejects_non_plugin_instances():
    registry = PluginRegistry()
    with pytest.raises(PluginError) as excinfo:
        registry.register(object())
    assert excinfo.value.code == PLUGIN_LOAD_FAILED


def test_register_rejects_plugin_without_manifest():
    class NoManifest(CapabilityPlugin):
        pass

    registry = PluginRegistry()
    with pytest.raises(PluginError, match="PluginManifest"):
        registry.register(NoManifest())


def test_register_rejects_duplicate_plugin_names():
    registry = PluginRegistry()
    registry.register(EchoPlugin())
    with pytest.raises(PluginError, match="already registered"):
        registry.register(EchoPlugin())


def test_register_rejects_missing_handler_methods():
    class Broken(CapabilityPlugin):
        manifest = PluginManifest(
            name="broken", version="0.1.0", description="Missing handler.",
            author="BioSuite Ultra",
            capabilities=(_cap("ghost", "ghost", EMPTY_SCHEMA),),
        )

    registry = PluginRegistry()
    with pytest.raises(PluginError, match="not a callable method"):
        registry.register(Broken())
    assert registry.list_capabilities() == []
    assert registry.list_plugins() == []


def test_register_class_instantiates_and_rejects_bad_inputs():
    registry = PluginRegistry()
    manifest = registry.register_class(EchoPlugin)
    assert manifest.name == "demo"

    with pytest.raises(PluginError, match="CapabilityPlugin subclass"):
        registry.register_class(object)
    with pytest.raises(PluginError, match="CapabilityPlugin subclass"):
        registry.register_class(42)

    class Exploding(CapabilityPlugin):
        manifest = EchoPlugin.manifest

        def __init__(self):
            raise RuntimeError("no constructor")

    with pytest.raises(PluginError, match="could not instantiate"):
        PluginRegistry().register_class(Exploding)


def test_unregister_removes_plugin_and_reports_unknown_names():
    registry = PluginRegistry()
    plugin = EchoPlugin()
    registry.register(plugin)
    registry.unregister("demo")
    assert plugin.unloaded is True
    assert registry.list_plugins() == []
    assert registry.list_capabilities() == []

    with pytest.raises(PluginError) as excinfo:
        registry.unregister("demo")
    assert excinfo.value.code == CAPABILITY_NOT_FOUND


def test_invoke_runs_handler_and_returns_result():
    registry = PluginRegistry()
    registry.register(EchoPlugin())
    assert registry.invoke("plugin.demo.echo", {"text": "hi"}) == {"text": "hi"}
    assert registry.invoke("plugin.demo.ping") == {"pong": True}


def test_invoke_rejects_unknown_capabilities():
    registry = PluginRegistry()
    with pytest.raises(PluginError) as excinfo:
        registry.invoke("plugin.demo.echo", {"text": "hi"})
    assert excinfo.value.code == CAPABILITY_NOT_FOUND


def test_invoke_rejects_non_object_arguments_and_schema_violations():
    registry = PluginRegistry()
    registry.register(EchoPlugin())
    with pytest.raises(PluginError) as excinfo:
        registry.invoke("plugin.demo.echo", ["hi"])
    assert excinfo.value.code == INVALID_ARGUMENTS

    with pytest.raises(PluginError) as excinfo:
        registry.invoke("plugin.demo.echo", {})
    assert excinfo.value.code == INVALID_ARGUMENTS
    assert excinfo.value.details["violations"]

    with pytest.raises(PluginError) as excinfo:
        registry.invoke("plugin.demo.echo", {"text": "hi", "extra": 1})
    assert excinfo.value.code == INVALID_ARGUMENTS


def test_invoke_wraps_handler_exceptions_and_preserves_plugin_errors():
    registry = PluginRegistry()
    registry.register(EchoPlugin())

    with pytest.raises(PluginError) as excinfo:
        registry.invoke("plugin.demo.boom")
    assert excinfo.value.code == CAPABILITY_FAILED
    assert "kaboom" in excinfo.value.message

    with pytest.raises(PluginError) as excinfo:
        registry.invoke("plugin.demo.refuse")
    assert excinfo.value.code == INVALID_ARGUMENTS


def test_invoke_reports_a_mutated_invalid_schema_as_manifest_error():
    registry = PluginRegistry()
    registry.register(EchoPlugin())
    descriptor = registry.get_capability("plugin.demo.echo")
    descriptor.input_schema["unsupportedKeyword"] = True
    with pytest.raises(PluginError) as excinfo:
        registry.invoke("plugin.demo.echo", {"text": "hi"})
    assert excinfo.value.code == MANIFEST_INVALID


def test_worker_isolation_requires_a_plugin_directory():
    class WorkerPlugin(CapabilityPlugin):
        manifest = PluginManifest(
            name="worker_plugin", version="0.1.0", description="Worker plugin.",
            author="BioSuite Ultra",
            capabilities=(_cap("ping", "ping", EMPTY_SCHEMA),),
            isolation="worker",
        )

        def ping(self):
            return {"pong": True}

    registry = PluginRegistry()
    with pytest.raises(PluginError, match="worker isolation requires a plugin directory"):
        registry.register(WorkerPlugin())
    assert registry.list_capabilities() == []
    with pytest.raises(PluginError, match="worker isolation requires a plugin directory"):
        registry.register_class(WorkerPlugin)
