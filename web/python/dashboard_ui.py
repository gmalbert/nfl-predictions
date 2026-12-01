"""Translate the existing dashboard's view calls into React render data."""

import base64
import functools
import json
import math
import sys
import time
from collections import Counter
from contextlib import contextmanager
from numbers import Integral, Real
from types import ModuleType


class Stop(BaseException):
    pass


class Rerun(BaseException):
    pass


class State(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


class Cache:
    def __init__(self):
        self.values = {}

    def __call__(self, fn=None, *, ttl=None, **kwargs):
        def decorate(func):
            @functools.wraps(func)
            def cached(*args, **kwargs):
                key = (func.__code__.co_filename, func.__qualname__, repr(args), repr(kwargs))
                now = time.monotonic()
                if key not in self.values or (ttl is not None and now - self.values[key][0] > ttl):
                    self.values[key] = (now, func(*args, **kwargs))
                result = self.values[key][1]
                return result.copy(deep=True) if isinstance(result, pd.DataFrame) else result

            return cached
        return decorate(fn) if fn is not None else decorate

    def clear(self):
        self.values.clear()


def value(v):
    if v is None or v is pd.NA or v is pd.NaT:
        return None
    if pd.api.types.is_bool(v):
        return bool(v)
    if isinstance(v, Integral):
        return int(v)
    if isinstance(v, Real):
        return float(v) if math.isfinite(v) else None
    if isinstance(v, str):
        return v
    if isinstance(v, (tuple, list)):
        return [value(item) for item in v]
    if isinstance(v, dict):
        return {str(key): value(item) for key, item in v.items()}
    return str(v)


class ColumnConfig:
    def __getattr__(self, kind):
        def config(label=None, **props):
            return {"kind": kind, "label": label, **value(props)}
        return config


class Block:
    def __init__(self, ui, node, replace=False):
        self.ui = ui
        self.node = node
        self.children = node.setdefault("children", [])
        self.replace = replace

    @contextmanager
    def activate(self):
        self.ui.stack.append(self)
        try:
            yield self
        finally:
            self.ui.stack.pop()

    def __enter__(self):
        self.ui.stack.append(self)
        return self

    def __exit__(self, *exc):
        self.ui.stack.pop()

    def __getattr__(self, name):
        fn = getattr(self.ui, name)

        def bound(*args, **kwargs):
            with self.activate():
                return fn(*args, **kwargs)

        return bound

    def clear(self):
        self.children.clear()

    def empty(self):
        self.clear()


class Dashboard(ModuleType):
    browser = True

    def __init__(self):
        super().__init__("streamlit")
        self.cache_data = Cache()
        self.column_config = ColumnConfig()
        self.sessions = {}

    def begin(self, page, query, origin, event):
        self.page = page
        self.query_params = query
        self.session_state = self.sessions.setdefault(page, State())
        self.session_state["app_base_url"] = f"{origin}/"
        self.origin = origin
        self.main = Block(self, {"type": "main"})
        self.sidebar = Block(self, {"type": "sidebar"})
        self.stack = [self.main]
        self.counts = Counter()
        self.downloads = {}
        self.toasts = []
        self.event = event or {}
        self.navigation_target = None

    def result(self):
        return json.dumps({"main": self.main.children, "sidebar": self.sidebar.children, "toasts": self.toasts,
                           "navigate": self.navigation_target}, allow_nan=False)

    def emit(self, node_type, **props):
        block = self.stack[-1]
        if block.replace and not block.node.get("group"):
            block.clear()
        node = {"type": node_type, **props}
        block.children.append(node)
        return node

    def block(self, kind, **props):
        return Block(self, self.emit(kind, **props))

    def set_page_config(self, **kwargs):
        pass

    def stop(self):
        raise Stop()

    def rerun(self):
        raise Rerun()

    experimental_rerun = rerun

    def switch_page(self, page):
        self.navigation_target = str(page)
        raise Stop()

    def markdown(self, body, unsafe_allow_html=False, **kwargs):
        self.emit("markdown", body=str(body), html=unsafe_allow_html)

    def write(self, *items, **kwargs):
        for item in items:
            if isinstance(item, (pd.DataFrame, pd.Series)):
                self.dataframe(item)
            else:
                self.markdown(item)

    def title(self, body, **kwargs):
        self.emit("heading", body=str(body), level=1)

    def header(self, body, **kwargs):
        self.emit("heading", body=str(body), level=2)

    def subheader(self, body, **kwargs):
        self.emit("heading", body=str(body), level=3)

    def caption(self, body, **kwargs):
        self.emit("caption", body=str(body))

    def code(self, body, **kwargs):
        self.emit("code", body=str(body))

    text = code

    def divider(self):
        self.emit("divider")

    def info(self, body, **kwargs):
        self.emit("alert", tone="info", body=str(body))

    def success(self, body, **kwargs):
        self.emit("alert", tone="success", body=str(body))

    def warning(self, body, **kwargs):
        self.emit("alert", tone="warning", body=str(body))

    def error(self, body, **kwargs):
        self.emit("alert", tone="error", body=str(body))

    def toast(self, body, **kwargs):
        self.toasts.insert(0, {"type": "toast", "body": str(body), "icon": kwargs.get("icon"), "id": str(body)})

    def metric(self, label, value, delta=None, **kwargs):
        self.emit("metric", label=str(label), value=str(value), delta=None if delta is None else str(delta),
                  deltaColor=kwargs.get("delta_color", "normal"), help=kwargs.get("help"),
                  visibility=kwargs.get("label_visibility", "visible"))

    def columns(self, spec, **kwargs):
        widths = [1] * spec if isinstance(spec, int) else list(spec)
        columns = self.block("columns", widths=widths, align=kwargs.get("vertical_alignment", "top"))
        with columns:
            return [self.block("group") for _ in widths]

    def tabs(self, labels, **kwargs):
        with self.block("tabs"):
            return [self.block("tab", label=label) for label in labels]

    def expander(self, label, expanded=False, **kwargs):
        return self.block("expander", label=label, expanded=expanded)

    def container(self, **kwargs):
        return self.block("group")

    def empty(self):
        return Block(self, self.emit("group"), replace=True)

    @contextmanager
    def spinner(self, text, **kwargs):
        yield

    def progress(self, value, text=None):
        return Progress(self.emit("progress", value=value, text=text))

    def image(self, image, width=None, **kwargs):
        filename = str(image).replace("\\", "/")
        url = filename if filename.startswith(("http://", "https://")) else "/static/files/" + filename
        self.emit("image", url=url, width=width, alt=kwargs.get("caption", filename.rsplit("/", 1)[-1]))

    def dataframe(self, data, *, column_config=None, column_order=None, hide_index=None, height=None, **kwargs):
        styles = []
        if hasattr(data, "_compute") and hasattr(data, "data"):
            styler = data._compute()
            styles = [[r, c, dict(properties)] for (r, c), properties in styler.ctx.items()]
            data = styler.data
        frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        self.emit("table", columns=[str(col) for col in frame.columns],
                  rows=[value(row) for row in frame.itertuples(index=False, name=None)],
                  indexes=[] if hide_index else [value(index) for index in frame.index], styles=styles,
                  config=value(column_config or {}), order=value(list(column_order)) if column_order is not None else None,
                  height=value(height), fixed=kwargs.get("fixed", False))

    def table(self, data):
        self.dataframe(data, fixed=True)

    def plotly_chart(self, fig, **kwargs):
        self.emit("plot", figure=json.loads(fig.to_json()))

    def line_chart(self, data, **kwargs):
        frame = pd.DataFrame(data)
        self.emit("plot", figure={"data": [
            {"x": [value(index) for index in frame.index], "y": [value(item) for item in frame[column]],
             "type": "scatter", "mode": "lines", "name": str(column)}
            for column in frame.columns], "layout": {}})

    def widget_id(self, kind, label, key=None):
        base = f"{self.page}:{kind}:{key if key is not None else label}"
        self.counts[base] += 1
        return f"{base}:{self.counts[base]}"

    def input(self, kind, label, default, *, key=None, options=None, format_func=str, **props):
        widget = self.widget_id(kind, label, key)
        state_key = key if key is not None else widget
        lookup = list(options) if options is not None else None
        current = self.session_state.get(state_key, default)
        multi = kind == "multiselect"
        if self.event.get("id") == widget:
            current = self.event.get("value")
            if lookup is not None:
                current = [lookup[i] for i in current] if multi else (lookup[current] if current is not None else None)
                if multi and props.get("max_selections") is not None:
                    current = current[:props["max_selections"]]
            if kind == "range":
                current = tuple(current)
        if lookup is not None:
            if multi:
                current = [item for item in (current or []) if item in lookup]
                display = [lookup.index(item) for item in current]
            else:
                current = current if current in lookup else default
                display = lookup.index(current) if current in lookup else None
        else:
            if kind in ("number", "range", "slider"):
                numeric = int if isinstance(default[0] if kind == "range" else default, Integral) else float
                def normalize(item):
                    item = numeric(item)
                    lo = props.get("min")
                    hi = props.get("max")
                    return max(lo, item) if lo is not None and item < lo else min(hi, item) if hi is not None else item
                current = default if current is None else current
                current = tuple(normalize(item) for item in current) if kind == "range" else normalize(current)
            display = value(current)
        self.session_state[state_key] = current
        labels = [str(format_func(item)) for item in lookup] if lookup is not None else None
        fields = ("min", "max", "step", "help", "disabled", "placeholder", "width", "height", "horizontal",
                  "format", "label_visibility", "max_selections")
        self.emit("widget", kind=kind, label=str(label), id=widget, value=display, options=labels,
                  **{name: value(props[name]) for name in fields if name in props})
        return current

    def selectbox(self, label, options, index=0, format_func=str, key=None, **kwargs):
        options = list(options)
        initial = options[index] if options and index is not None else None
        return self.input("select", label, initial, key=key, options=options, format_func=format_func, **kwargs)

    def radio(self, label, options, index=0, format_func=str, key=None, **kwargs):
        options = list(options)
        initial = options[index] if options and index is not None else None
        return self.input("radio", label, initial, key=key, options=options, format_func=format_func, **kwargs)

    def multiselect(self, label, options, default=None, format_func=str, key=None, **kwargs):
        return self.input("multiselect", label, list(default) if default is not None else [],
                          key=key, options=options, format_func=format_func, **kwargs)

    def slider(self, label, min_value=None, max_value=None, value=None, step=None, key=None, **kwargs):
        default = value if value is not None else min_value
        kind = "range" if isinstance(default, (list, tuple)) else "slider"
        return self.input(kind, label, default, key=key, min=min_value, max=max_value, step=step, **kwargs)

    def number_input(self, label, min_value=None, max_value=None, value=None, step=None, key=None, **kwargs):
        default = value if value is not None else min_value if min_value is not None else 0
        return self.input("number", label, default, key=key, min=min_value, max=max_value, step=step, **kwargs)

    def checkbox(self, label, value=False, key=None, **kwargs):
        return self.input("checkbox", label, value, key=key, **kwargs)

    def text_input(self, label, value="", key=None, **kwargs):
        return self.input("text", label, value, key=key, **kwargs)

    def text_area(self, label, value="", key=None, **kwargs):
        return self.input("textarea", label, value, key=key, **kwargs)

    def button(self, label, key=None, **kwargs):
        widget = self.widget_id("button", label, key)
        self.emit("button", id=widget, label=label, primary=kwargs.get("type") == "primary",
                  help=kwargs.get("help"), disabled=kwargs.get("disabled", False), width=kwargs.get("width"))
        return self.event.get("id") == widget and not kwargs.get("disabled", False)

    def download_button(self, label, data, file_name=None, mime=None, key=None, **kwargs):
        widget = self.widget_id("download", label, key)
        self.downloads[widget] = data.encode() if isinstance(data, str) else bytes(data)
        self.emit("download", id=widget, label=label, fileName=file_name, mime=mime, icon=kwargs.get("icon"))
        return False

    def iframe(self, html, height=None, **kwargs):
        if height != 0:
            self.emit("iframe", html=html, height=height)

    def download(self, key):
        return base64.b64encode(self.downloads[key]).decode("ascii")


class Progress:
    def __init__(self, node):
        self.node = node

    def progress(self, value, text=None):
        self.node.update(value=value, text=text)

    def empty(self):
        self.node["type"] = "empty"


def install():
    global pd
    import pandas as pd

    ui = Dashboard()
    components = ModuleType("streamlit.components")
    components.v1 = ModuleType("streamlit.components.v1")
    components.v1.html = ui.iframe
    ui.components = components
    sys.modules.update({"streamlit": ui, "streamlit.components": components, "streamlit.components.v1": components.v1})
    return ui
