"""Plugins & Offline ML tab: schema-driven form for registered capabilities.

The tab is driven by the same headless registry the CLI and the agent gateway
use: it lists every registered plugin capability, builds an input form from
the capability's JSON Schema, invokes it on the app's background worker and
shows the JSON result.  Offline ML models shipped under ``biosuite/ml/weights``
are listed next to the form.
"""
from __future__ import annotations

import json

import customtkinter as ctk

from ..themes import FONT_FAMILY

_JSON_TYPES = ("object", "array")


class PluginsTabMixin:
    """Provides the Plugins & Offline ML tab."""

    @staticmethod
    def _plugins_initial_capability(descriptors):
        if not descriptors:
            return None
        return sorted(descriptors)[0]

    def _build_plugins_frame(self):
        T = self.T
        f = ctk.CTkFrame(self.content, fg_color=T['bg'])
        self.frames['plugins'] = f
        self._section_header(f, "Plugins & Offline ML")

        from ...plugins import get_plugin_registry
        registry = get_plugin_registry()
        self._plugin_descriptors = {d.id: d for d in registry.list_capabilities()}
        self._plugin_inputs = {}

        card = self._card(f)
        card.pack(fill='both', expand=True, padx=4, pady=4)

        left = ctk.CTkFrame(card, fg_color='transparent')
        left.pack(side='left', fill='both', expand=True, padx=(12, 6), pady=12)
        right = ctk.CTkFrame(card, fg_color='transparent')
        right.pack(side='right', fill='both', expand=True, padx=(6, 12), pady=12)

        self._label(left, 'Capability', 'sub').pack(anchor='w')
        self._plugin_capability_menu = ctk.CTkOptionMenu(
            left, values=list(self._plugin_descriptors) or ["(no capabilities)"],
            command=self._plugins_select_capability,
            font=(FONT_FAMILY, 11), width=320)
        self._plugin_capability_menu.pack(anchor='w', pady=(2, 6))
        self._plugin_summary = self._label(left, '', 'small')
        self._plugin_summary.pack(anchor='w')
        self._plugin_form_frame = ctk.CTkFrame(left, fg_color='transparent')
        self._plugin_form_frame.pack(fill='x', pady=(8, 4))
        self._plugin_run_button = ctk.CTkButton(
            left, text='Run capability', command=self._plugins_run,
            font=(FONT_FAMILY, 12), width=160)
        self._plugin_run_button.pack(anchor='w', pady=(4, 0))

        self._label(right, 'Result', 'sub').pack(anchor='w')
        self._plugin_result = self._text_box(right, height=200)
        self._plugin_result.pack(fill='both', expand=True, pady=(2, 6))

        models_row = ctk.CTkFrame(right, fg_color='transparent')
        models_row.pack(fill='x')
        self._label(models_row, 'Offline models', 'sub').pack(side='left')
        self._plugin_refresh_button = ctk.CTkButton(
            models_row, text='Refresh', command=self._plugins_refresh_models,
            font=(FONT_FAMILY, 11), width=80)
        self._plugin_refresh_button.pack(side='right')
        self._plugin_models = self._text_box(right, height=110)
        self._plugin_models.pack(fill='x', pady=(2, 0))

        initial = self._plugins_initial_capability(self._plugin_descriptors)
        self._plugin_capability_menu.set(initial or "(no capabilities)")
        self._plugins_select_capability(initial)
        self._plugins_refresh_models()

    def _plugins_make_widget(self, parent, spec):
        enum = spec.get("enum")
        if isinstance(enum, list) and enum:
            return ctk.CTkOptionMenu(
                parent, values=[str(value) for value in enum],
                font=(FONT_FAMILY, 11), width=180)
        if spec.get("type") == "boolean":
            return ctk.CTkSwitch(parent, text="")
        return ctk.CTkEntry(parent, font=(FONT_FAMILY, 11), width=200)

    def _plugins_select_capability(self, capability_id):
        for child in self._plugin_form_frame.winfo_children():
            child.destroy()
        self._plugin_inputs = {}
        descriptor = self._plugin_descriptors.get(capability_id)
        if descriptor is None:
            self._plugin_summary.configure(text="No plugin capability selected.")
            return
        self._plugin_summary.configure(text=descriptor.summary)
        schema = descriptor.input_schema or {}
        properties = schema.get("properties", {})
        required = set(schema.get("required", []))
        for name in sorted(properties):
            spec = properties[name] if isinstance(properties[name], dict) else {}
            row = ctk.CTkFrame(self._plugin_form_frame, fg_color='transparent')
            row.pack(fill='x', pady=2)
            label = f"{name}*" if name in required else name
            self._label(row, label, 'small').pack(side='left', padx=(0, 6))
            widget = self._plugins_make_widget(row, spec)
            widget.pack(side='left', fill='x', expand=True)
            self._plugin_inputs[name] = (spec, widget)

    def _plugins_collect_arguments(self):
        arguments = {}
        for name, (spec, widget) in self._plugin_inputs.items():
            enum = spec.get("enum")
            if isinstance(enum, list) and enum:
                arguments[name] = enum[[str(value) for value in enum].index(widget.get())]
                continue
            kind = spec.get("type", "string")
            if kind == "boolean":
                arguments[name] = bool(widget.get())
                continue
            raw = widget.get()
            if kind == "integer":
                if raw.strip():
                    arguments[name] = int(raw)
            elif kind == "number":
                if raw.strip():
                    arguments[name] = float(raw)
            elif kind in _JSON_TYPES:
                if raw.strip():
                    arguments[name] = json.loads(raw)
            else:
                arguments[name] = raw
        return arguments

    def _set_plugin_result(self, text):
        self._plugin_result.delete("1.0", "end")
        self._plugin_result.insert("1.0", text)

    def _plugins_run(self):
        capability_id = self._plugin_capability_menu.get()
        if capability_id not in self._plugin_descriptors:
            self._set_plugin_result("No capability selected.")
            return
        try:
            arguments = self._plugins_collect_arguments()
        except (TypeError, ValueError) as exc:
            self._set_plugin_result(f"Invalid input: {exc}")
            return
        from ...plugins import PluginError, get_plugin_registry

        def work():
            return get_plugin_registry().invoke(capability_id, arguments)

        def done(result):
            self._set_plugin_result(json.dumps(result, indent=2))

        def failed(exc):
            if isinstance(exc, PluginError):
                self._set_plugin_result(json.dumps(exc.to_dict(), indent=2))
            else:
                self._set_plugin_result(f"Error: {exc}")

        self._run_bg(work, on_result=done, on_error=failed,
                     status=f"Running {capability_id}...")

    def _plugins_refresh_models(self):
        from ...ml import get_model_registry
        lines = []
        for model in get_model_registry().list_models():
            metrics = model["card"]["metrics"]
            lines.append(
                f"{model['name']} {model['version']} | task: {model['task']} | "
                f"labels: {', '.join(model['labels'])} | "
                f"accuracy: {metrics.get('accuracy')}")
        self._plugin_models.delete("1.0", "end")
        self._plugin_models.insert("1.0", "\n".join(lines) or "No offline models available.")
