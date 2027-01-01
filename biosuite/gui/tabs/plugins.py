"""Plugins & Offline ML tab: schema-driven form for registered capabilities.

The tab is driven by the same headless registry the CLI and the agent gateway
use.  Capabilities are labelled with the CLI action they correspond to
(``ml list-models``, ``ml predict``, ``plugin run <id>``), the form is built
from the capability's JSON Schema, invocation runs on the app's background
worker and failures render the same ``{"error": {...}}`` JSON envelope the CLI
prints.  Offline models shipped under ``biosuite/ml/weights`` are listed next
to the form.
"""
from __future__ import annotations

import json
from pathlib import Path
from tkinter import filedialog

import customtkinter as ctk

from ...plugins.messaging import format_error
from ...plugins.vocabulary import capability_command, capability_label
from ...plugins.watcher import PluginWatcher
from ..themes import FONT_BODY, FONT_SMALL

_JSON_TYPES = ("object", "array")


class PluginsTabMixin:
    """Provides the Plugins & Offline ML tab."""

    @staticmethod
    def _plugins_initial_capability(descriptors):
        if not descriptors:
            return None
        return sorted(descriptors)[0]

    def _plugins_combo(self, parent, values, *, height=36, font=FONT_BODY, command=None):
        T = self.T
        return ctk.CTkComboBox(
            parent, values=list(values), command=command, height=height, font=font,
            corner_radius=8, state='readonly', fg_color=T['input_bg'],
            border_color=T['border'], button_color=T['accent'],
            button_hover_color=T['accent_dim'], dropdown_fg_color=T['card'],
            dropdown_hover_color=T['border'], dropdown_text_color=T['text'],
            text_color=T['text'])

    def _build_plugins_frame(self):
        T = self.T
        f = ctk.CTkFrame(self.content, fg_color=T['bg'])
        self.frames['plugins'] = f
        self._section_header(f, "Plugins & Offline ML")

        from ...plugins import get_plugin_registry
        registry = get_plugin_registry()
        self._plugin_descriptors = {d.id: d for d in registry.list_capabilities()}
        self._plugin_label_to_id = {}
        self._plugin_inputs = {}
        self._plugin_watcher = None
        self._plugin_last_result = None

        body = ctk.CTkFrame(f, fg_color='transparent')
        body.pack(fill='both', expand=True)

        left = self._card(body)
        left.pack(side='left', fill='both', expand=True, padx=(0, 6))
        right = self._card(body)
        right.pack(side='right', fill='both', expand=True, padx=(6, 0))

        self._label(left, 'Capability', 'sub').pack(anchor='w', padx=14, pady=(14, 4))
        self._plugin_capability_menu = self._plugins_combo(
            left, self._plugins_capability_labels(),
            command=self._plugins_select_capability)
        self._plugin_capability_menu.pack(fill='x', padx=14, pady=(0, 6))
        self._plugin_summary = self._label(left, '', 'small')
        self._plugin_summary.configure(wraplength=380)
        self._plugin_summary.pack(anchor='w', padx=14)
        self._plugin_cli_hint = self._label(left, '', 'dim')
        self._plugin_cli_hint.pack(anchor='w', padx=14, pady=(2, 0))
        self._plugin_form_frame = ctk.CTkFrame(left, fg_color='transparent')
        self._plugin_form_frame.pack(fill='x', padx=14, pady=(10, 4))

        run_row = ctk.CTkFrame(left, fg_color='transparent')
        run_row.pack(fill='x', padx=14, pady=(6, 0))
        self._plugin_run_button = self._action_button(run_row, 'Run', self._plugins_run)
        self._plugin_run_button.pack(side='left')
        self._plugin_load_button = self._action_button(
            run_row, 'Load plugin...', self._plugins_load_dialog, 'secondary')
        self._plugin_load_button.pack(side='left', padx=(8, 0))

        watch_row = ctk.CTkFrame(left, fg_color='transparent')
        watch_row.pack(fill='x', padx=14, pady=(10, 14))
        self._plugin_watch_switch = ctk.CTkSwitch(
            watch_row, text="Watch folders", command=self._plugins_toggle_watch,
            font=FONT_SMALL, progress_color=T['accent'], fg_color=T['border'],
            button_color=T['text'], text_color=T['text_dim'])
        self._plugin_watch_switch.pack(side='left')
        self._plugin_reload_button = self._action_button(
            watch_row, 'Reload', self._plugins_reload_now, 'secondary')
        self._plugin_reload_button.pack(side='right')

        self._label(right, 'Result', 'sub').pack(anchor='w', padx=14, pady=(14, 4))
        self._plugin_result = self._text_box(right, height=220)
        self._plugin_result.pack(fill='both', expand=True, padx=14, pady=(0, 6))
        result_row = ctk.CTkFrame(right, fg_color='transparent')
        result_row.pack(fill='x', padx=14, pady=(0, 10))
        self._plugin_plot_button = self._action_button(
            result_row, 'Plot result', self._plugins_plot_result, 'secondary')
        self._plugin_plot_button.pack(side='left')
        self._plugin_copy_button = self._action_button(
            result_row, 'Copy JSON', self._plugins_copy_result, 'ghost')
        self._plugin_copy_button.pack(side='left', padx=(8, 0))

        models_row = ctk.CTkFrame(right, fg_color='transparent')
        models_row.pack(fill='x', padx=14)
        self._label(models_row, 'Offline models', 'sub').pack(side='left')
        self._plugin_train_button = self._action_button(
            models_row, 'Train model...', self._plugins_train_model, 'secondary')
        self._plugin_train_button.pack(side='right')
        self._plugin_refresh_button = self._action_button(
            models_row, 'Refresh', self._plugins_refresh_models, 'ghost')
        self._plugin_refresh_button.pack(side='right', padx=(0, 6))
        self._plugin_models = self._text_box(right, height=110)
        self._plugin_models.pack(fill='x', padx=14, pady=(6, 14))

        initial = self._plugins_initial_capability(self._plugin_descriptors)
        self._plugins_set_capability_value(initial)
        self._plugins_select_capability(initial)
        self._plugins_refresh_models()

    def _plugins_set_capability_value(self, capability_id):
        self._plugin_capability_menu.set(
            capability_label(capability_id) if capability_id else "(no capabilities)")

    def _plugins_capability_labels(self):
        self._plugin_label_to_id = {
            capability_label(cid): cid for cid in sorted(self._plugin_descriptors)}
        return list(self._plugin_label_to_id) or ["(no capabilities)"]

    def _plugins_capability_id(self, value):
        if value in self._plugin_descriptors:
            return value
        return self._plugin_label_to_id.get(value)

    def _plugins_make_widget(self, parent, spec):
        T = self.T
        enum = spec.get("enum")
        if isinstance(enum, list) and enum:
            combo = self._plugins_combo(parent, [str(value) for value in enum],
                                        height=32, font=FONT_SMALL)
            combo.set(str(enum[0]))
            return combo
        if spec.get("type") == "boolean":
            return ctk.CTkCheckBox(
                parent, text="", width=24, height=24, corner_radius=6,
                fg_color=T['accent'], hover_color=T['accent_dim'],
                border_color=T['border_light'], checkmark_color=T['on_accent'])
        return self._input_entry(parent, "", height=32, width=220)

    def _plugins_select_capability(self, value):
        capability_id = self._plugins_capability_id(value)
        for child in self._plugin_form_frame.winfo_children():
            child.destroy()
        self._plugin_inputs = {}
        self._plugin_last_result = None
        self._set_plugin_result("")
        descriptor = self._plugin_descriptors.get(capability_id)
        if descriptor is None:
            self._plugin_summary.configure(text="No plugin capability selected.")
            self._plugin_cli_hint.configure(text="")
            return
        self._plugin_summary.configure(text=descriptor.summary)
        schema = descriptor.input_schema or {}
        properties = schema.get("properties", {})
        self._plugin_cli_hint.configure(
            text="CLI: " + capability_command(capability_id, sorted(properties)))
        required = set(schema.get("required", []))
        for name in sorted(properties):
            spec = properties[name] if isinstance(properties[name], dict) else {}
            row = ctk.CTkFrame(self._plugin_form_frame, fg_color='transparent')
            row.pack(fill='x', pady=3)
            label = f"{name}*" if name in required else name
            self._label(row, label, 'small').pack(side='left', padx=(0, 8))
            widget = self._plugins_make_widget(row, spec)
            widget.pack(side='left', fill='x', expand=True)
            self._plugin_inputs[name] = (spec, widget)

    def _plugins_collect_arguments(self):
        arguments = {}
        for name, (spec, widget) in self._plugin_inputs.items():
            enum = spec.get("enum")
            if isinstance(enum, list) and enum:
                values = [str(value) for value in enum]
                arguments[name] = enum[values.index(widget.get())]
                continue
            kind = spec.get("type", "string")
            if kind == "boolean":
                arguments[name] = bool(widget.get())
                continue
            raw = widget.get()
            if kind == "integer":
                if raw.strip():
                    try:
                        arguments[name] = int(raw)
                    except ValueError:
                        raise ValueError(
                            f"field {name!r} expects an integer, got {raw!r}") from None
            elif kind == "number":
                if raw.strip():
                    try:
                        arguments[name] = float(raw)
                    except ValueError:
                        raise ValueError(
                            f"field {name!r} expects a number, got {raw!r}") from None
            elif kind in _JSON_TYPES:
                if raw.strip():
                    try:
                        arguments[name] = json.loads(raw)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"field {name!r} is not valid JSON: {exc}") from None
            else:
                arguments[name] = raw
        return arguments

    def _set_plugin_result(self, text):
        self._plugin_result.delete("1.0", "end")
        self._plugin_result.insert("1.0", text)

    def _plugins_show_error(self, exc):
        self._plugin_last_result = None
        self._set_plugin_result(format_error(exc))

    def _plugins_set_busy(self, busy):
        if busy:
            self._plugin_run_button.configure(
                state='disabled', text='Running...',
                text_color_disabled=self.T['on_accent'])
        else:
            self._plugin_run_button.configure(state='normal', text='Run')

    def _plugins_run(self):
        capability_id = self._plugins_capability_id(self._plugin_capability_menu.get())
        if capability_id not in self._plugin_descriptors:
            self._plugins_show_error(ValueError("no capability selected"))
            return
        try:
            arguments = self._plugins_collect_arguments()
        except (TypeError, ValueError) as exc:
            self._plugins_show_error(exc)
            return
        from ...plugins import get_plugin_registry

        self._plugin_last_result = None
        self._set_plugin_result("")
        self._plugins_set_busy(True)

        def work():
            return get_plugin_registry().invoke(capability_id, arguments)

        def done(result):
            self._plugin_last_result = result
            self._set_plugin_result(json.dumps(result, indent=2))
            self._plugins_set_busy(False)

        def failed(exc):
            self._plugins_show_error(exc)
            self._plugins_set_busy(False)

        self._run_bg(work, on_result=done, on_error=failed,
                     status=f"Running {capability_id}...")

    def _plugins_plot_result(self):
        result = self._plugin_last_result
        if not isinstance(result, dict) or not isinstance(result.get("scores"), dict):
            self._msg_warning(
                "Nothing to plot",
                "Run ml predict first: probability charts are available for "
                "prediction results.")
            return
        try:
            from ...ml.viz import prediction_probability_figure
            figure = prediction_probability_figure(result, self.T)
        except ImportError:
            self._msg_warning(
                "Plotly Not Available",
                "Install plotly for interactive plots: pip install plotly")
            return
        except Exception as exc:
            self._msg_error("Error", f"Failed to build the prediction plot: {exc}")
            return
        self._show_interactive_plot(figure, title="Prediction probabilities")

    def _plugins_copy_result(self):
        content = self._plugin_result.get("1.0", "end-1c").strip()
        if not content:
            self._set_status("Nothing to copy yet")
            return
        self.clipboard_clear()
        self.clipboard_append(content)
        self._set_status("Result copied to clipboard")

    def _plugins_load_dialog(self):
        directory = filedialog.askdirectory(
            title="Select a plugin folder (plugin.json + __init__.py)")
        if not directory:
            return
        self._plugins_load_directory(directory)

    def _plugins_load_directory(self, directory):
        from ...plugins import PluginError, get_plugin_registry, load_plugin_from_directory
        registry = get_plugin_registry()
        try:
            manifest, plugin = load_plugin_from_directory(directory)
            registered = {row["name"] for row in registry.list_plugins()}
            if manifest.name in registered:
                registry.unregister(manifest.name)
            registry.register(plugin, directory=Path(directory))
        except PluginError as exc:
            self._plugins_show_error(exc)
            return None
        self._plugins_refresh_capabilities()
        self._plugins_refresh_models()
        self._set_status(f"Loaded plugin {manifest.name} {manifest.version}")
        return manifest

    def _plugins_train_model(self):
        fasta = filedialog.askopenfilename(
            title="Training FASTA",
            filetypes=[("FASTA", "*.fa *.fasta *.fna"), ("All files", "*.*")])
        if not fasta:
            return
        labels_path = filedialog.askopenfilename(
            title="Labels file (one label per FASTA record)",
            filetypes=[("Text", "*.txt"), ("All files", "*.*")])
        if not labels_path:
            return
        output = filedialog.asksaveasfilename(
            title="Save trained model", defaultextension=".npz",
            filetypes=[("NPZ model", "*.npz")])
        if not output:
            return
        from ...core.sequence import read_fasta
        from ...ml import fit_and_save

        output_path = Path(output)
        self._set_plugin_result("")
        self._plugins_set_busy(True)

        def work():
            records = read_fasta(fasta)
            if not records:
                raise ValueError(f"could not read FASTA records from {fasta}")
            labels = [line.strip() for line in
                      Path(labels_path).read_text(encoding="utf-8").splitlines()
                      if line.strip()]
            if len(labels) != len(records):
                raise ValueError(f"{len(records)} FASTA records but {len(labels)} labels")
            return fit_and_save(output_path, [seq for _header, seq in records],
                                labels, name=output_path.stem)

        def done(metadata):
            self._plugin_last_result = None
            self._set_plugin_result(json.dumps(metadata, indent=2))
            self._plugins_refresh_models()
            self._set_status(
                f"Saved {output_path.name} ({output_path.stat().st_size} bytes)")
            self._plugins_set_busy(False)

        def failed(exc):
            self._plugins_show_error(exc)
            self._plugins_set_busy(False)

        self._run_bg(work, on_result=done, on_error=failed, status="Training model...")

    def _plugins_toggle_watch(self):
        if self._plugin_watch_switch.get():
            from ...plugins import get_plugin_registry
            self._plugin_watcher = PluginWatcher(
                get_plugin_registry(), on_event=self._on_plugin_watch_event,
                interval=1.0)
            self._plugin_watcher.start()
            self._set_status("Watching plugin folders...")
            return
        if self._plugin_watcher is not None:
            self._plugin_watcher.stop()
            self._plugin_watcher = None
        self._set_status("Stopped watching plugin folders")

    def _on_plugin_watch_event(self, event):
        self.after(0, lambda e=event: self._plugins_apply_watch_event(e))

    def _plugins_apply_watch_event(self, event):
        self._plugins_refresh_capabilities()
        self._plugins_refresh_models()
        detail = event.get("plugin") or event.get("directory", "")
        self._set_status(f"Plugin {event.get('event', 'update')}: {detail}")

    def _plugins_refresh_capabilities(self):
        from ...plugins import get_plugin_registry
        current = self._plugins_capability_id(self._plugin_capability_menu.get())
        self._plugin_descriptors = {
            d.id: d for d in get_plugin_registry().list_capabilities()}
        self._plugin_capability_menu.configure(values=self._plugins_capability_labels())
        selected = (current if current in self._plugin_descriptors
                    else self._plugins_initial_capability(self._plugin_descriptors))
        self._plugins_set_capability_value(selected)
        self._plugins_select_capability(selected)

    def _plugins_reload_now(self):
        watcher = self._plugin_watcher
        if watcher is None:
            from ...plugins import get_plugin_registry
            watcher = PluginWatcher(get_plugin_registry())
        events = watcher.scan()
        self._plugins_refresh_capabilities()
        self._plugins_refresh_models()
        self._set_status(f"Reloaded: {len(events)} plugin event(s)")
        return events

    def _plugins_refresh_models(self):
        from ...ml import get_model_registry
        lines = []
        for model in get_model_registry().list_models():
            metrics = model["card"]["metrics"]
            lines.append(
                f"{model['name']} {model['version']} | task: {model['task']} | "
                f"labels: {', '.join(model['labels'])} | "
                f"accuracy: {metrics.get('accuracy')} | "
                f"roc_auc: {metrics.get('roc_auc')}")
        self._plugin_models.delete("1.0", "end")
        self._plugin_models.insert(
            "1.0", "\n".join(lines) or "No offline models available.")
