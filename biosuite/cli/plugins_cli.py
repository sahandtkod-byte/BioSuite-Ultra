"""Human CLI for the headless plugin registry and offline ML models.

Like the agent gateway commands, these subcommands live outside
``COMMAND_REGISTRY`` (the pinned v7.0.1 human command set): they take
sub-actions and JSON arguments rather than positional sequence operands.

    biosuite plugin list [--json]
    biosuite plugin load <directory>
    biosuite plugin run <capability_id> ['{"arg": "value"}' | -]
    biosuite plugin watch [dirs...] [--interval N] [--once]
    biosuite ml list-models [--json]
    biosuite ml predict <model> <sequence>
    biosuite ml train <fasta> <labels> <output.npz> [--k N] [--alphabet ACGT]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List

__all__ = ["V8_COMMANDS", "dispatch_v8_command"]

V8_COMMANDS = ("plugin", "ml")

_PLUGIN_USAGE = "biosuite plugin list|load|run|watch ..."
_ML_USAGE = "biosuite ml list-models|predict|train ..."


def _usage(text: str) -> int:
    print(f"Usage: {text}", file=sys.stderr)
    return 2


def _cmd_plugin(argv: List[str]) -> int:
    from biosuite.plugins import (
        INVALID_ARGUMENTS,
        PluginError,
        get_plugin_registry,
        load_plugin_from_directory,
    )
    from biosuite.plugins.messaging import format_error, format_error_document
    from biosuite.plugins.vocabulary import capability_label

    if not argv or argv[0] == "list":
        registry = get_plugin_registry()
        if "--json" in argv[1:]:
            print(json.dumps(registry.manifest(), indent=2))
            return 0
        plugins = registry.list_plugins()
        if not plugins:
            print("No plugins registered.")
            return 0
        for row in plugins:
            print(f"{row['name']} {row['version']}  ({row['description']})")
            for capability in row["capabilities"]:
                print(f"  {capability}  ->  {capability_label(capability)}")
        return 0

    action = argv[0]
    if action == "load":
        if len(argv) != 2:
            return _usage("biosuite plugin load <directory>")
        registry = get_plugin_registry()
        directory = Path(argv[1])
        try:
            manifest, plugin = load_plugin_from_directory(directory)
            registered = {row["name"] for row in registry.list_plugins()}
            reloaded = manifest.name in registered
            if reloaded:
                registry.unregister(manifest.name)
            registry.register(plugin, directory=directory)
        except PluginError as exc:
            print(format_error(exc), file=sys.stderr)
            return 2
        capabilities = ", ".join(
            manifest.qualified_id(cap.id) for cap in manifest.capabilities)
        verb = "Reloaded" if reloaded else "Loaded"
        print(f"{verb} plugin {manifest.name} {manifest.version}: {capabilities}")
        return 0

    if action == "watch":
        directories: List[str] = []
        once = False
        interval = 2.0
        index = 1
        while index < len(argv):
            token = argv[index]
            if token == "--once":
                once = True
                index += 1
            elif token == "--interval":
                if index + 1 >= len(argv):
                    return _usage("biosuite plugin watch [dirs...] [--interval N] [--once]")
                try:
                    interval = float(argv[index + 1])
                except ValueError:
                    print(format_error_document(
                        INVALID_ARGUMENTS, "--interval must be a number"), file=sys.stderr)
                    return 2
                index += 2
            else:
                directories.append(token)
                index += 1
        from biosuite.plugins import PluginWatcher

        def report(event: dict) -> None:
            detail = event.get("plugin") or event.get("directory", "")
            print(f"{event['event']}: {detail}")

        watcher = PluginWatcher(get_plugin_registry(),
                                directories=directories or None,
                                interval=interval, on_event=report)
        if once:
            if not watcher.scan():
                print("No plugin changes.")
            return 0
        try:
            while True:
                watcher.scan()
                time.sleep(interval)
        except KeyboardInterrupt:
            print("Stopped watching.")
            return 0

    if action == "run":
        if len(argv) not in (2, 3):
            return _usage(
                "biosuite plugin run <capability_id> ['{\"arg\": \"value\"}' | -]")
        arguments = {}
        if len(argv) == 3:
            raw = sys.stdin.read() if argv[2] == "-" else argv[2]
            try:
                arguments = json.loads(raw)
            except json.JSONDecodeError as exc:
                print(format_error_document(
                    INVALID_ARGUMENTS,
                    f"arguments are not valid JSON: {exc}"), file=sys.stderr)
                return 2
            if not isinstance(arguments, dict):
                print(format_error_document(
                    INVALID_ARGUMENTS, "arguments must be a JSON object"),
                    file=sys.stderr)
                return 2
        try:
            result = get_plugin_registry().invoke(argv[1], arguments)
        except PluginError as exc:
            print(format_error(exc), file=sys.stderr)
            return 2 if exc.status in (400, 404, 422) else 1
        print(json.dumps(result, indent=2))
        return 0

    return _usage(_PLUGIN_USAGE)


def _parse_train_args(argv: List[str]):
    """Split ``train`` arguments into positionals and ``--k`` / ``--alphabet``."""
    k = 4
    alphabet = "ACGT"
    positional: List[str] = []
    index = 0
    while index < len(argv):
        token = argv[index]
        if token == "--k" and index + 1 < len(argv):
            try:
                k = int(argv[index + 1])
            except ValueError:
                return None, None, None, "--k must be an integer"
            index += 2
        elif token == "--alphabet" and index + 1 < len(argv):
            alphabet = argv[index + 1]
            index += 2
        else:
            positional.append(token)
            index += 1
    return k, alphabet, positional, None


def _cmd_ml(argv: List[str]) -> int:
    if not argv:
        return _usage(_ML_USAGE)
    action = argv[0]

    if action == "list-models":
        from biosuite.ml import get_model_registry
        models = get_model_registry().list_models()
        if "--json" in argv[1:]:
            print(json.dumps(models, indent=2))
            return 0
        for model in models:
            metrics = model["card"]["metrics"]
            print(f"{model['name']} {model['version']}  task={model['task']}  "
                  f"labels={','.join(model['labels'])}  "
                  f"accuracy={metrics.get('accuracy')}  roc_auc={metrics.get('roc_auc')}")
        return 0

    if action == "predict":
        if len(argv) != 3:
            return _usage("biosuite ml predict <model> <sequence>")
        from biosuite.ml import ModelNotFoundError, get_model_registry
        from biosuite.plugins.messaging import format_error_document
        try:
            prediction = get_model_registry().predict(argv[1], argv[2])
        except (ModelNotFoundError, ValueError) as exc:
            print(format_error_document("INVALID_ARGUMENTS", str(exc)),
                  file=sys.stderr)
            return 2
        print(json.dumps(prediction.to_dict(), indent=2))
        return 0

    if action == "train":
        from biosuite.plugins.messaging import format_error_document
        k, alphabet, positional, error = _parse_train_args(argv[1:])
        if error is not None:
            print(format_error_document("INVALID_ARGUMENTS", error), file=sys.stderr)
            return 2
        if len(positional) != 3:
            return _usage(
                "biosuite ml train <fasta> <labels> <output.npz> [--k N] [--alphabet ACGT]")
        from biosuite.core.sequence import read_fasta
        from biosuite.ml import fit_and_save
        records = read_fasta(positional[0])
        if not records:
            print(format_error_document(
                "INVALID_ARGUMENTS",
                f"could not read FASTA records from {positional[0]}"), file=sys.stderr)
            return 2
        label_path = Path(positional[1])
        if not label_path.is_file():
            print(format_error_document(
                "INVALID_ARGUMENTS", f"labels file not found: {label_path}"),
                file=sys.stderr)
            return 2
        labels = [line.strip() for line in
                  label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(labels) != len(records):
            print(format_error_document(
                "INVALID_ARGUMENTS",
                f"{len(records)} FASTA records but {len(labels)} labels"),
                file=sys.stderr)
            return 2
        output = Path(positional[2])
        try:
            metadata = fit_and_save(output, [seq for _header, seq in records], labels,
                                    k=k, alphabet=alphabet, name=output.stem)
        except ValueError as exc:
            print(format_error_document("INVALID_ARGUMENTS", str(exc)),
                  file=sys.stderr)
            return 2
        print(f"Saved {output} ({output.stat().st_size} bytes); "
              f"metrics: {json.dumps(metadata['card']['metrics'])}")
        return 0

    return _usage(_ML_USAGE)


def dispatch_v8_command(command: str, argv: List[str]) -> int:
    """Run a ``plugin`` or ``ml`` subcommand and return a process exit code."""
    if command == "plugin":
        return _cmd_plugin(list(argv))
    return _cmd_ml(list(argv))
