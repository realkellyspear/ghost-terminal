"""Focused regression tests that do not load a model or initialize native backends."""
import ast
import asyncio
import io
import json
import logging
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import wave
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union
from unittest import mock

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, ValidationError, model_validator

import build_terminal
import package_release
import terminal_web


def load_server_constants(*names):
    source = Path(__file__).resolve().parents[1] / "ghost_terminal.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    nodes = [
        node for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id in names for target in node.targets)
    ]
    namespace = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
    return {name: namespace[name] for name in names}


def load_server_parts(*names, extra=None):
    source = Path(__file__).resolve().parents[1] / "ghost_terminal.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    wanted = set(names)
    nodes = [
        node for node in tree.body
        if (
            isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted
        ) or (
            isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id in wanted for target in node.targets)
        )
    ]
    for node in nodes:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            node.decorator_list = []
    namespace = {
        "Any": Any, "Dict": Dict, "List": List, "Literal": Literal, "Optional": Optional, "Union": Union,
        "BaseModel": BaseModel, "ConfigDict": ConfigDict, "Field": Field,
        "StrictInt": StrictInt, "StrictStr": StrictStr, "model_validator": model_validator,
        "Path": Path, "io": io, "log": logging.getLogger("tests"), "os": os,
        "re": re, "subprocess": subprocess, "sys": sys, "tempfile": tempfile,
        "threading": threading, "wave": wave,
    }
    namespace.update(extra or {})
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
    return namespace


class HTTPError(Exception):
    def __init__(self, status_code, detail):
        self.status_code = status_code
        super().__init__(detail)


class RegressionTests(unittest.TestCase):
    def test_reasoning_filter(self):
        ns = load_server_parts("_strip_think_blocks", "_ThinkGate")
        strip = ns["_strip_think_blocks"]
        for source, expected in [
            ("<think>secret</think>", ""),
            ("before <THINK>secret</THINK> after", "before  after"),
            ("before <think>unfinished", "before "),
        ]:
            with self.subTest(source=source):
                self.assertEqual(strip(source), expected)
        gate = ns["_ThinkGate"](False)
        self.assertEqual("".join(gate.feed(part) for part in ["hi <th", "ink>secret</th", "ink> there"]) + gate.flush(), "hi  there")

    def test_generation_and_model_operations_exclude_one_another(self):
        ns = load_server_parts("EngineState", extra={"Llama": object, "HTTPException": HTTPError})
        state = ns["EngineState"]()
        state.llm = object()
        self.assertTrue(state.begin_operation())
        self.assertFalse(state.begin_operation())
        with self.assertRaises(HTTPError):
            state.begin_generation(True)
        state.end_operation()
        generation = state.begin_generation(False)
        self.assertFalse(state.begin_operation())
        state.end_generation(generation)
        self.assertTrue(state.begin_operation())
        state.end_operation()

    def test_non_streaming_think_only_response_is_empty(self):
        state = types.SimpleNamespace(
            llm=types.SimpleNamespace(create_chat_completion=lambda **kwargs: {
                "choices": [{"message": {"content": "<think>secret</think>", "reasoning_content": "secret"}}],
                "usage": {},
            }),
            begin_generation=lambda streaming: 1,
            end_generation=lambda generation_id: None,
        )
        ns = load_server_parts("_strip_think_blocks", "chat_completions", extra={
            "STATE": state, "ChatRequest": object, "HTTPException": HTTPError, "time": time,
            "_prepare_messages": lambda req: ([], False, False),
            "_chat_completion_args": lambda req, messages: {},
        })
        result = ns["chat_completions"](types.SimpleNamespace(stream=False, model="test"))
        self.assertEqual(result["choices"][0]["message"], {"content": ""})

    def test_port_is_reserved_until_socket_is_closed(self):
        ns = load_server_parts("_reserve_server_socket", extra={"socket": socket})
        with socket.socket() as occupied:
            occupied.bind(("127.0.0.1", 0))
            port = occupied.getsockname()[1]
            with mock.patch.dict(os.environ, {"GHOST_API_PORT": str(port)}):
                with self.assertRaises(OSError):
                    ns["_reserve_server_socket"]("127.0.0.1")
        with mock.patch.dict(os.environ, {"GHOST_API_PORT": str(port)}):
            chosen, listener = ns["_reserve_server_socket"]("127.0.0.1")
            try:
                self.assertEqual(chosen, port)
                with socket.socket() as other:
                    with self.assertRaises(OSError):
                        other.bind(("127.0.0.1", port))
            finally:
                listener.close()

    def test_failed_tts_cli_does_not_return_stale_audio(self):
        ns = load_server_parts("read_aloud", extra={
            "_clean_text_for_speech": lambda text: text,
            "_resolve_piper_model_path": lambda voice: Path("voice.onnx"),
            "_PIPER_LOCK": threading.Lock(), "_PIPER_VOICES": {},
            "RESOURCE_DIR": Path("."), "IS_FROZEN": False,
        })
        piper = types.ModuleType("piper")
        piper.PiperVoice = types.SimpleNamespace(load=mock.Mock(side_effect=RuntimeError("failure")))
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "GHoSt-Terminal"
            output_dir.mkdir()
            (output_dir / "current_speech.wav").write_bytes(b"old audio")
            with mock.patch.dict(sys.modules, {"piper": piper}), \
                 mock.patch.object(tempfile, "gettempdir", return_value=directory), \
                 mock.patch.object(subprocess, "run", side_effect=subprocess.CalledProcessError(1, "piper")):
                with self.assertRaises(subprocess.CalledProcessError):
                    ns["read_aloud"]("hello", play_locally=False)
            self.assertEqual([p.name for p in output_dir.iterdir()], ["current_speech.wav"])

    def test_origin_guard_rejects_cross_origin_and_allows_native_clients(self):
        class FakeResponse:
            def __init__(self, body, status_code, media_type):
                self.status_code = status_code

            async def __call__(self, scope, receive, send):
                await send({"status": self.status_code})

        ns = load_server_parts("LocalOriginMiddleware", extra={"Response": FakeResponse})

        async def app(scope, receive, send):
            await send({"status": 200})

        middleware = ns["LocalOriginMiddleware"](app, "http://127.0.0.1:5555")

        async def check(headers):
            result = []
            async def send(message):
                result.append(message["status"])
            await middleware({"type": "http", "headers": headers}, None, send)
            return result[0]

        self.assertEqual(asyncio.run(check([])), 200)
        self.assertEqual(asyncio.run(check([(b"origin", b"http://127.0.0.1:5555")])), 200)
        self.assertEqual(asyncio.run(check([(b"origin", b"https://evil.example")])), 403)
        self.assertEqual(asyncio.run(check([(b"sec-fetch-site", b"cross-site")])), 403)

    def test_failed_build_preserves_existing_executable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "assets").mkdir()
            (root / "assets" / "ghost_icon.ico").touch()
            (root / "ghost_terminal.html").touch()
            executable = root / "GHoSt-Terminal.exe"
            executable.write_bytes(b"working executable")
            with mock.patch.object(build_terminal, "HERE", root), \
                 mock.patch.object(build_terminal, "_copy_external_backends", return_value=["cpu"]), \
                 mock.patch.object(build_terminal.subprocess, "check_call", side_effect=RuntimeError("build failed")):
                with self.assertRaises(RuntimeError):
                    build_terminal.build(allow_cpu_only=True)
            self.assertEqual(executable.read_bytes(), b"working executable")

    def test_release_staging_refuses_existing_content(self):
        with tempfile.TemporaryDirectory() as directory:
            stage = Path(directory)
            important = stage / "important.txt"
            important.write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                package_release.stage_clean_release(stage)
            self.assertEqual(important.read_text(encoding="utf-8"), "keep")

    def test_failed_zip_preserves_existing_release(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            release = root / "release.zip"
            release.write_bytes(b"existing release")
            with mock.patch.object(package_release.zipfile, "ZipFile", side_effect=RuntimeError("zip failed")):
                with self.assertRaises(RuntimeError):
                    package_release.build_release_zip(root, release)
            self.assertEqual(release.read_bytes(), b"existing release")

    def test_high_context_and_token_limits(self):
        constants = load_server_constants(
            "DEFAULT_N_CTX", "MIN_N_CTX", "MAX_N_CTX", "MAX_UI_MAX_TOKENS", "DEFAULT_SETTINGS"
        )
        ns = load_server_parts(
            "ChatFormat", "Message", "JsonSchemaSpec", "ResponseFormat",
            "ToolFunctionSpec", "ToolSpec", "ChatRequest",
            "LoadRequest", "PreflightRequest", "LoaderSettings", "_chat_completion_args",
            extra={
                **constants,
                "load_settings": lambda: {"max_tokens": 512},
                "secrets": types.SimpleNamespace(randbelow=lambda n: 0),
            },
        )
        max_n_ctx = constants["MAX_N_CTX"]
        self.assertGreaterEqual(max_n_ctx, 262144)

        for cls in (ns["LoadRequest"], ns["PreflightRequest"], ns["LoaderSettings"]):
            for ctx in (65000, 65536, 131072, max_n_ctx):
                obj = cls(model="test.gguf", n_ctx=ctx)
                self.assertEqual(obj.n_ctx, ctx)
            for bad_ctx in (511, max_n_ctx + 1):
                with self.assertRaises(ValidationError):
                    cls(model="test.gguf", n_ctx=bad_ctx)

        req_completion = ns["ChatRequest"](
            model="test.gguf",
            messages=[{"role": "user", "content": "hi"}],
            max_completion_tokens=65536,
        )
        args = ns["_chat_completion_args"](req_completion, [{"role": "user", "content": "hi"}])
        self.assertEqual(args["max_tokens"], 65536)

        req_both = ns["ChatRequest"](
            model="test.gguf",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=4096,
            max_completion_tokens=65536,
        )
        args_both = ns["_chat_completion_args"](req_both, [{"role": "user", "content": "hi"}])
        self.assertEqual(args_both["max_tokens"], 4096)

    def test_preflight_reports_and_warns_on_declared_context_length(self):
        class FakeField:
            def __init__(self, value):
                self._value = value

            def contents(self):
                return self._value

        class FakeTensor:
            def __init__(self, name, n_elements, n_bytes, shape=()):
                self.name = name
                self.n_elements = n_elements
                self.n_bytes = n_bytes
                self.shape = shape

        declared_ctx = {"value": 40960}

        class FakeGGUFReader:
            def __init__(self, path):
                self.fields = {
                    "general.architecture": FakeField("qwen35"),
                    "qwen35.block_count": FakeField(2),
                    "qwen35.embedding_length": FakeField(1024),
                    "qwen35.attention.head_count": FakeField(4),
                    "qwen35.attention.head_count_kv": FakeField(2),
                    "qwen35.attention.key_length": FakeField(256),
                    "qwen35.attention.value_length": FakeField(256),
                    "qwen35.context_length": FakeField(declared_ctx["value"]),
                    "qwen35.ssm.conv_kernel": FakeField(4),
                    "qwen35.ssm.inner_size": FakeField(1024),
                    "qwen35.ssm.state_size": FakeField(64),
                    "qwen35.ssm.group_count": FakeField(4),
                    "general.file_type": FakeField(17),
                }
                self.tensors = [
                    FakeTensor("blk.0.ssm_conv1d.weight", 4 * 1536, 1024 * 1024, (4, 1536)),
                    FakeTensor("blk.1.attn_k.weight", 1024 * 512, 1024 * 1024),
                    FakeTensor("blk.1.attn_v.weight", 1024 * 512, 1024 * 1024),
                ]

        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / "test.gguf").write_bytes(b"GGUF")
            ns = load_server_parts("_gguf_value", "preflight_model", extra={
                "MODEL_DIR": model_dir,
                "GGUFReader": FakeGGUFReader,
                "LlamaFileType": lambda x: types.SimpleNamespace(name="MOSTLY_Q5_K_M"),
                "llama_cpp": types.SimpleNamespace(GGML_TYPE_F16=1, GGML_TYPE_Q8_0=8),
                "BACKEND_NAME": "cuda",
                "GIB": 1024 ** 3,
                "GPU_MAX_UTILIZATION": 0.95,
                "GPU_SAFETY_RESERVE_BYTES": 768 * 1024 ** 2,
                "_probe_nvidia_gpus": lambda: [{"name": "RTX Test", "total_bytes": 16 * 1024 ** 3, "free_bytes": 14 * 1024 ** 3}],
                "HTTPException": HTTPError,
            })

            over_plan = ns["preflight_model"]("test.gguf", 65000, flash_attn=True)
            self.assertEqual(over_plan["model_context_length"], 40960)
            self.assertEqual(over_plan["n_gpu_layers"], 2)
            self.assertTrue(any("exceeds this GGUF's declared context_length (40,960)" in w for w in over_plan["warnings"]))

            declared_ctx["value"] = 262144
            ok_plan = ns["preflight_model"]("test.gguf", 65000, flash_attn=True)
            self.assertEqual(ok_plan["model_context_length"], 262144)
            self.assertEqual(ok_plan["warnings"], [])

    def test_ui_context_input_and_error_formatting(self):
        html = (Path(__file__).resolve().parents[1] / "ghost_terminal.html").read_text(encoding="utf-8")
        self.assertIn('id="context-size" min="512" max="262144" step="1"', html)
        self.assertIn("function extractApiError(data, status)", html)

    def test_sidebar_icons_folder_contains_valid_png_placeholders(self):
        icons_dir = Path(__file__).resolve().parents[1] / "assets" / "icons"
        expected = [
            "ghost_toggle.png",
            "nav_new_chat.png",
            "nav_save_clear.png",
            "nav_config.png",
            "nav_settings.png",
            "nav_info.png",
        ]
        for filename in expected:
            with self.subTest(filename=filename):
                icon_path = icons_dir / filename
                self.assertTrue(icon_path.is_file(), f"Missing icon: {icon_path}")
                data = icon_path.read_bytes()
                self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertGreater(len(data), 100)

    def test_loader_settings_validates_all_five_themes_and_icon_styles(self):
        constants = load_server_constants(
            "DEFAULT_N_CTX", "MIN_N_CTX", "MAX_N_CTX", "MAX_UI_MAX_TOKENS", "DEFAULT_SETTINGS"
        )
        ns = load_server_parts("ChatFormat", "LoaderSettings", extra=constants)
        LoaderSettings = ns["LoaderSettings"]

        default_cfg = LoaderSettings()
        self.assertEqual(default_cfg.ui_theme, "ghost-cyan")
        self.assertEqual(default_cfg.ui_icon_style, "auto")

        for theme in ("ghost-cyan", "paper-light", "phosphor-amber", "blood-moon", "stealth-mono"):
            for style in ("custom", "auto", "minimal"):
                cfg = LoaderSettings(ui_theme=theme, ui_icon_style=style)
                self.assertEqual(cfg.ui_theme, theme)
                self.assertEqual(cfg.ui_icon_style, style)

        with self.assertRaises(ValidationError):
            LoaderSettings(ui_theme="invalid-theme")

    def test_stream_generator_emits_telemetry_meta_chunk(self):
        chunks_in = [
            {"choices": [{"delta": {"content": "Hello"}}]},
            {"choices": [{"delta": {"content": " world"}, "finish_reason": "stop"}]},
        ]
        state = types.SimpleNamespace(
            llm=types.SimpleNamespace(create_chat_completion=lambda **kwargs: iter(chunks_in)),
            abort_requested=False,
            loaded_context_size=8192,
            loaded_vram_bytes=4 * 1024 ** 3,
            loaded_gpu_layers=32,
            end_generation=lambda generation_id: None,
        )
        ns = load_server_parts("_ThinkGate", "_sse", "_stream_generator", extra={
            "STATE": state,
            "ChatRequest": object,
            "time": time,
            "json": json,
            "log": logging.getLogger("tests"),
            "_chat_completion_args": lambda req, messages: {},
        })
        req = types.SimpleNamespace(model="test.gguf")
        emitted = list(ns["_stream_generator"](req, [{"role": "user", "content": "hi"}], 1, False))
        meta_events = [
            json.loads(item[6:].strip())
            for item in emitted
            if item.startswith("data: {") and '"ghost_meta"' in item
        ]
        self.assertEqual(len(meta_events), 1)
        meta = meta_events[0]["ghost_meta"]
        self.assertIn("prefill_sec", meta)
        self.assertIn("tok_per_sec", meta)
        self.assertEqual(meta["n_ctx"], 8192)
        self.assertGreaterEqual(meta["ctx_pct"], 0)
        self.assertEqual(meta["vram_gb"], 4.0)

    def test_ui_has_sidebar_five_themes_telemetry_and_no_pcp_features(self):
        html = (Path(__file__).resolve().parents[1] / "ghost_terminal.html").read_text(encoding="utf-8")

        # Original GHoSt Cyan palette preserved
        for token in ("--bg: #060c12;", "--cyan: #22e8f2;", "--aqua: #14f0c4;", "--panel: #0d1822;"):
            self.assertIn(token, html)

        # Sidebar structure, icons, themes, telemetry, and preserved controls
        for required in (
            'id="side-rail"',
            'id="rail-toggle-btn"',
            'class="rail-bottom"',
            'id="new-chat-button"',
            'id="save-clear-button"',
            'id="nav-config-button"',
            'id="nav-app-settings-button"',
            'id="nav-info-button"',
            "/assets/icons/ghost_toggle.png",
            "/assets/icons/nav_new_chat.png",
            "/assets/icons/nav_save_clear.png",
            "/assets/icons/nav_config.png",
            "/assets/icons/nav_settings.png",
            "/assets/icons/nav_info.png",
            'html[data-theme="ghost-cyan"]',
            'html[data-theme="paper-light"]',
            'html[data-theme="phosphor-amber"]',
            'html[data-theme="blood-moon"]',
            'html[data-theme="stealth-mono"]',
            'id="ui-theme-select"',
            'id="ui-icon-style-select"',
            'theme === "ghost-cyan" ? "custom" : "minimal"',
            'class="rail-ghost-svg icon-min"',
            'class="icon-min"',
            'id="model-badge"',
            'id="telemetry-pill"',
            'id="flash-attn"',
            'id="temp-slider"',
            'id="tts-voice"',
            "function readAloud(",
        ):
            self.assertIn(required, html)

        # Hard boundaries: zero PCP features ported
        for forbidden in (
            "nav_personas",
            "nav_profile",
            "nav_memories",
            "nav_archive",
            "nav_phone_tunnel",
            "openPersonaModal",
            "openMemoriesModal",
            "openArchiveModal",
            "openRemoteModal",
            "saveAttachmentToArchive",
        ):
            self.assertNotIn(forbidden, html)

    def test_vision_pairing_and_multimodal_sanitization(self):
        ns = load_server_parts(
            "_VISION_MODEL_RE",
            "_MMPROJ_IGNORE_TOKENS",
            "_QUANT_SUFFIX_RE",
            "_MODEL_FAMILY_RE",
            "_PARAM_SIZE_RE",
            "_SAFE_DATA_IMAGE_URL_RE",
            "_MAX_IMAGE_DATA_URL_CHARS",
            "_MAX_IMAGES_PER_MESSAGE",
            "_is_mmproj_filename",
            "_looks_like_vision_model",
            "_extract_model_families",
            "_extract_param_sizes",
            "_family_tokens",
            "scan_mmproj_files",
            "_find_paired_mmproj",
            "_sanitize_message_content",
            extra={"GIB": 1024 ** 3, "HTTPException": HTTPError},
        )
        self.assertTrue(ns["_is_mmproj_filename"]("mmproj-Qwen3-VL-8B-f16.gguf"))
        self.assertFalse(ns["_is_mmproj_filename"]("Qwen3-14B-Q5_K_M.gguf"))
        self.assertTrue(ns["_looks_like_vision_model"]("Qwen3-VL-8B-Instruct-Q5_K_M.gguf"))
        self.assertFalse(ns["_looks_like_vision_model"]("Qwen3-14B-Q5_K_M.gguf"))

        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / "Qwen3-VL-8B-Instruct-Q5_K_M.gguf").write_bytes(b"model")
            (model_dir / "mmproj-Qwen3-VL-8B-Instruct-f16.gguf").write_bytes(b"mmproj")
            (model_dir / "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.i1-Q5_K_M.gguf").write_bytes(b"model")
            (model_dir / "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.mmproj-Q8_0.gguf").write_bytes(b"mmproj")
            (model_dir / "Gemma4-12B-QAT-Uncensored-HuahuaCS-Balanced-Q4_K_M.gguf").write_bytes(b"model")
            (model_dir / "Qwen3-14B-Q5_K_M.gguf").write_bytes(b"model")
            ns["MODEL_DIR"] = model_dir
            self.assertEqual(
                ns["_find_paired_mmproj"]("Qwen3-VL-8B-Instruct-Q5_K_M.gguf", "auto"),
                "mmproj-Qwen3-VL-8B-Instruct-f16.gguf",
            )
            self.assertEqual(
                ns["_find_paired_mmproj"]("DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.i1-Q5_K_M.gguf", "auto"),
                "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.mmproj-Q8_0.gguf",
            )
            self.assertIsNone(ns["_find_paired_mmproj"]("Gemma4-12B-QAT-Uncensored-HuahuaCS-Balanced-Q4_K_M.gguf", "auto"))
            self.assertIsNone(ns["_find_paired_mmproj"]("Qwen3-14B-Q5_K_M.gguf", "auto"))
            self.assertIsNone(ns["_find_paired_mmproj"]("Qwen3-VL-8B-Instruct-Q5_K_M.gguf", "none"))

        safe_img = "data:image/png;base64,iVBORw0KGgo="
        mixed = [
            {"type": "text", "text": "Describe this"},
            {"type": "image_url", "image_url": {"url": safe_img}},
            {"type": "image_url", "image_url": {"url": "http://127.0.0.1/evil.png"}},
        ]
        cleaned_vision = ns["_sanitize_message_content"](mixed, keep_images=True)
        self.assertEqual(len(cleaned_vision), 2)
        self.assertEqual(cleaned_vision[1]["image_url"]["url"], safe_img)
        cleaned_text_only = ns["_sanitize_message_content"](mixed, keep_images=False)
        self.assertEqual(cleaned_text_only, "Describe this")

    def test_loader_settings_and_requests_support_vision_and_web_fields(self):
        constants = load_server_constants(
            "DEFAULT_N_CTX",
            "MIN_N_CTX",
            "MAX_N_CTX",
            "MAX_UI_MAX_TOKENS",
            "DEFAULT_SETTINGS",
        )
        ns = load_server_parts(
            "ChatFormat",
            "LoadRequest",
            "PreflightRequest",
            "LoaderSettings",
            extra=constants,
        )
        cfg = ns["LoaderSettings"]()
        self.assertEqual(cfg.mmproj_model, "auto")
        self.assertFalse(cfg.web_enabled)
        self.assertEqual(cfg.web_provider, "auto")
        self.assertEqual(cfg.web_search_mode, "smart")
        self.assertTrue(cfg.web_cite_sources)

        updated = ns["LoaderSettings"](
            mmproj_model="mmproj-gemma-3-f16.gguf",
            web_enabled=True,
            web_provider="searxng",
            web_searxng_url="http://127.0.0.1:8888",
            web_search_mode="url_only",
        )
        self.assertEqual(updated.mmproj_model, "mmproj-gemma-3-f16.gguf")
        self.assertTrue(updated.web_enabled)
        self.assertEqual(updated.web_provider, "searxng")

        req = ns["LoadRequest"](model="model.gguf", mmproj_model="none")
        pre = ns["PreflightRequest"](model="model.gguf", mmproj_model="auto")
        self.assertEqual(req.mmproj_model, "none")
        self.assertEqual(pre.mmproj_model, "auto")

    def test_stream_generator_forwards_turn_meta_sources_and_image_tokens(self):
        chunks_in = [{"choices": [{"delta": {"content": "Grounded reply."}, "finish_reason": "stop"}]}]
        state = types.SimpleNamespace(
            llm=types.SimpleNamespace(create_chat_completion=lambda **kwargs: iter(chunks_in)),
            abort_requested=False,
            loaded_context_size=8192,
            loaded_vram_bytes=2 * 1024 ** 3,
            loaded_gpu_layers=20,
            last_turn_meta={
                "sources": [{"title": "Example", "url": "https://example.com"}],
                "warnings": [],
            },
            end_generation=lambda generation_id: None,
        )
        ns = load_server_parts("_ThinkGate", "_sse", "_stream_generator", extra={
            "STATE": state,
            "ChatRequest": object,
            "time": time,
            "json": json,
            "log": logging.getLogger("tests"),
            "_chat_completion_args": lambda req, messages: {},
        })
        req = types.SimpleNamespace(model="vision.gguf")
        multimodal_messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": "What is shown?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        }]
        emitted = list(ns["_stream_generator"](req, multimodal_messages, 7, False))
        meta_events = [
            json.loads(item[6:].strip())
            for item in emitted
            if item.startswith("data: {") and '"ghost_meta"' in item
        ]
        self.assertEqual(len(meta_events), 1)
        meta = meta_events[0]["ghost_meta"]
        self.assertEqual(meta["sources"][0]["url"], "https://example.com")
        self.assertGreaterEqual(meta["prompt_tokens_est"], 256)

    def test_terminal_web_ssrf_guard_and_intent_helpers(self):
        for unsafe in (
            "http://127.0.0.1:8000/",
            "http://localhost/admin",
            "http://169.254.169.254/latest/meta-data",
            "file:///C:/Windows/win.ini",
        ):
            with self.assertRaises(terminal_web.UnsafeURLError):
                terminal_web.validate_public_url(unsafe)

        urls = terminal_web.extract_urls_from_text("Check https://example.com/a, and https://example.org/b.")
        self.assertEqual(urls, ["https://example.com/a", "https://example.org/b"])
        self.assertFalse(terminal_web.has_external_web_intent("hey, good morning!"))
        self.assertTrue(terminal_web.has_external_web_intent("search for llama.cpp release notes"))
        self.assertTrue(terminal_web.has_external_web_intent("tell me about Gemma 4 release"))
        self.assertIn("Live web snippets", terminal_web.build_web_grounding_note(cite_sources=True))

        with mock.patch.object(terminal_web, "_search_ddg", return_value=[]), \
             mock.patch.object(terminal_web, "_search_wikipedia", return_value=[{"title": "Python", "url": "https://en.wikipedia.org/wiki/Python", "snippet": "ok"}]) as wiki_mock:
            hits = terminal_web.search_web("one two three four five six seven eight nine", provider="auto")
            self.assertEqual(len(hits), 1)
            wiki_mock.assert_called_once()

    def test_document_extraction_and_condensing(self):
        ns = load_server_parts(
            "MAX_DOC_UPLOAD_BYTES",
            "_SUPPORTED_TEXT_DOC_EXTS",
            "_SUPPORTED_HTML_DOC_EXTS",
            "_extract_document_text",
            "_condense_document_for_chat",
            extra={"json": json, "html_to_clean_text": terminal_web.html_to_clean_text},
        )
        self.assertEqual(ns["_extract_document_text"]("notes.txt", b"Hello GHoSt"), "Hello GHoSt")
        self.assertIn('"alpha": 1', ns["_extract_document_text"]("cfg.json", b'{"alpha": 1}'))
        self.assertIn("Body prose", ns["_extract_document_text"]("page.html", b"<html><title>T</title><body><p>Body prose</p></body></html>"))
        with self.assertRaises(ValueError):
            ns["_extract_document_text"]("app.exe", b"MZ\x00\x00")
        long_text = "A" * 20000
        condensed = ns["_condense_document_for_chat"]("big.txt", long_text)
        self.assertIn("OPENING SECTION", condensed)
        self.assertIn("CLOSING SECTION", condensed)
        self.assertLess(len(condensed), len(long_text))

    def test_ui_exposes_vision_documents_and_opt_in_web(self):
        html = (Path(__file__).resolve().parents[1] / "ghost_terminal.html").read_text(encoding="utf-8")
        for token in (
            'id="mmproj-select"',
            'id="chat-file-input"',
            'id="chat-image-input"',
            'id="attach-file-button"',
            'id="attach-image-button"',
            'id="web-toggle-button"',
            'id="web-enabled"',
            'id="web-provider"',
            'id="web-search-mode"',
            'id="chat-attachments-bar"',
            "handleChatFileSelect",
            "handleChatImageSelect",
            "chat-attachment-card",
            "source-chip",
        ):
            self.assertIn(token, html)

    def test_release_staging_preserves_nested_icon_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            stage = Path(directory) / "stage"
            (root / "assets" / "icons").mkdir(parents=True)
            (root / "backends" / "cuda").mkdir(parents=True)
            (root / "ghost_models").mkdir(parents=True)
            (root / "piper_models").mkdir(parents=True)
            (root / "GHoSt-Terminal.exe").write_bytes(b"exe")
            (root / "assets" / "ghost_icon.ico").write_bytes(b"ico")
            (root / "assets" / "icons" / "ghost_toggle.png").write_bytes(b"png")
            (root / "backends" / "cuda" / "ggml-cuda.dll").write_bytes(b"dll")
            (root / "ghost_models" / "README.md").write_text("models", encoding="utf-8")
            (root / "piper_models" / "README.md").write_text("voices", encoding="utf-8")

            with mock.patch.object(package_release, "ROOT", root):
                package_release.stage_clean_release(stage)

            self.assertTrue((stage / "assets" / "icons" / "ghost_toggle.png").is_file())

    def test_mtmd_chat_handler_thinking_toggle_and_unmatched_close_tag(self):
        ns = load_server_parts("_strip_think_blocks", "_apply_thinking_mode", extra={"STATE": None})
        strip = ns["_strip_think_blocks"]
        self.assertEqual(strip("secret reasoning\n</think>\nFinal answer").strip(), "Final answer")

        handler = types.SimpleNamespace(enable_thinking=True)
        ns["STATE"] = types.SimpleNamespace(
            llm=types.SimpleNamespace(chat_handler=handler),
            _think_handlers={},
            prompt_opens_think=True,
        )
        self.assertFalse(ns["_apply_thinking_mode"](False))
        self.assertFalse(handler.enable_thinking)
        self.assertTrue(ns["_apply_thinking_mode"](True))
        self.assertTrue(handler.enable_thinking)

        src = (Path(__file__).resolve().parents[1] / "ghost_terminal.py").read_text(encoding="utf-8")
        self.assertIn("class _GHoStMTMDChatHandler(MTMDChatHandler):", src)
        self.assertIn("enable_thinking=False", src)

    def test_preflight_supports_gemma4_per_layer_kv_lists_and_swa(self):
        class FakeField:
            def __init__(self, value):
                self._value = value

            def contents(self):
                return self._value

        class FakeGemma4Reader:
            def __init__(self, _path):
                self.fields = {
                    "general.architecture": FakeField("gemma4"),
                    "general.file_type": FakeField(15),
                    "gemma4.block_count": FakeField(6),
                    "gemma4.embedding_length": FakeField(3840),
                    "gemma4.context_length": FakeField(262144),
                    "gemma4.attention.head_count": FakeField(16),
                    "gemma4.attention.head_count_kv": FakeField([8, 8, 1, 8, 8, 1]),
                    "gemma4.attention.key_length": FakeField(512),
                    "gemma4.attention.value_length": FakeField(512),
                    "gemma4.attention.key_length_swa": FakeField(256),
                    "gemma4.attention.value_length_swa": FakeField(256),
                    "gemma4.attention.sliding_window": FakeField(1024),
                    "gemma4.attention.sliding_window_pattern": FakeField([True, True, False, True, True, False]),
                }
                self.tensors = []
                for idx in range(6):
                    self.tensors.append(types.SimpleNamespace(name=f"blk.{idx}.attn_k.weight", n_bytes=200 * 1024 ** 2, n_elements=100))
                    if idx not in (2, 5):  # Gemma 4 global attention layers tie V to K (no attn_v.weight)
                        self.tensors.append(types.SimpleNamespace(name=f"blk.{idx}.attn_v.weight", n_bytes=200 * 1024 ** 2, n_elements=100))

        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / "gemma4.gguf").write_bytes(b"GGUF")
            ns = load_server_parts("_gguf_value", "preflight_model", extra={
                "MODEL_DIR": model_dir,
                "GGUFReader": FakeGemma4Reader,
                "LlamaFileType": lambda x: types.SimpleNamespace(name="MOSTLY_Q4_K_M"),
                "llama_cpp": types.SimpleNamespace(GGML_TYPE_F16=1, GGML_TYPE_Q8_0=8),
                "BACKEND_NAME": "cuda",
                "N_BATCH": 512,
                "GIB": 1024 ** 3,
                "GPU_MAX_UTILIZATION": 0.95,
                "GPU_SAFETY_RESERVE_BYTES": 768 * 1024 ** 2,
                "_probe_nvidia_gpus": lambda: [{"name": "RTX Test", "total_bytes": 16 * 1024 ** 3, "free_bytes": 14 * 1024 ** 3}],
                "HTTPException": HTTPError,
            })

            plan = ns["preflight_model"]("gemma4.gguf", 32800, flash_attn=True)
            self.assertEqual(plan["architecture"], "gemma4")
            self.assertEqual(plan["n_gpu_layers"], 6)
            self.assertTrue(plan["kv_method"].startswith("hybrid_swa_"))
            naive_uniform_bytes = 6 * 32800 * 8 * (512 + 512) * 2
            self.assertLess(plan["kv_cache_estimate_bytes"], naive_uniform_bytes // 4)

    def test_ui_markdown_and_math_renderer(self):
        html = (Path(__file__).resolve().parents[1] / "ghost_terminal.html").read_text(encoding="utf-8")
        for token in (
            "function renderMathHtml(",
            "function formatInlineMarkdown(",
            "function copyCodeBlock(",
            "function renderAssistantBody(",
            "md-code-block",
            "md-code-lang",
            "math-inline",
            "math-display",
        ):
            self.assertIn(token, html)


if __name__ == "__main__":
    unittest.main()
