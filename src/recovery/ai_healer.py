"""L2 multimodal AI visual fault healer supporting OpenAI Chat Completions & Responses APIs."""
from __future__ import annotations

import base64
from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Callable
from urllib.parse import urlsplit, urlunsplit

import requests

from ok.util.logger import Logger
from src.notifications.qq_notifier import encode_frame_jpeg_base64
from src.security import unprotect_secret

from .options import (
    DEFAULT_AI_RECOVERY_CONFIG,
    KEY_AI_API_KEY,
    KEY_AI_API_URL,
    KEY_AI_ENABLED,
    KEY_AI_MODEL,
    KEY_AI_PROTOCOL,
    KEY_AI_TIMEOUT_SEC,
    PROTOCOL_AUTO,
    PROTOCOL_CHAT_COMPLETIONS,
    PROTOCOL_RESPONSES,
    get_ai_recovery_config,
)

logger = Logger.get_logger(__name__)

ALLOWED_ACTIONS = frozenset(
    {"click", "press_key", "wait", "refocus_game", "ready_to_resume", "abort"}
)
ALLOWED_KEYS = frozenset({"esc", "enter", "space", "tab", "f1"})
SAFE_RISK_LEVELS = frozenset({"safe", "caution"})
COORD_MIN = 0.02
COORD_MAX = 0.98
MAX_WAIT_SECONDS = 5.0

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)

_SYSTEM_PROMPT = (
    "你是《逆水寒手游》桌面版自动化脚本的安全故障恢复助手。"
    "你只能根据当前游戏截图、任务目标与预期可恢复状态，输出唯一一个严格合法的 JSON 对象，禁止输出任何多余解释文本。\n"
    "允许的动作白名单（action）：\n"
    '1. "click": 点击安全关闭/确认按钮，必须提供归一化坐标 x、y（0.02 <= x <= 0.98, 0.02 <= y <= 0.98）。\n'
    '2. "press_key": 按下安全按键，key 仅允许 "esc"、"enter"、"space"、"tab"、"f1"。\n'
    '3. "wait": 短暂等待动画或加载完成，seconds 必须满足 0 < seconds <= 5。\n'
    '4. "refocus_game": 请求重新聚焦游戏窗口。\n'
    '5. "ready_to_resume": 画面已回到任务预期可继续状态，交由程序原生视觉模块复核。\n'
    '6. "abort": 遇到充值、消费、删除、分解、聊天发送、账号安全、验证码或无法判断的高风险画面，立即中止。\n'
    "JSON 字段规范：\n"
    '{"action": "...", "risk_level": "safe|caution|high_risk", "reason": "简短中文原因", '
    '"diagnosis": "当前画面判断", "x": 0.5, "y": 0.5, "key": "esc", "seconds": 1.0}\n'
    "安全红线：绝对禁止点击充值、商城购买、消耗元宝/铜钱、丢弃/分解装备、退出登录、解散队伍或聊天发送按钮；"
    '遇到任何疑似高风险界面必须返回 {"action": "abort", "risk_level": "high_risk", "reason": "..."}。'
)


@dataclass
class AiAction:
    """Validated safe action planned by the multimodal vision model."""

    action: str
    reason: str = ""
    risk_level: str = "safe"
    x: float | None = None
    y: float | None = None
    key: str | None = None
    seconds: float | None = None
    diagnosis: str = ""
    confidence: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AiRecoveryResult:
    """Structured outcome of an L2 AI recovery attempt."""

    recovered: bool
    reason: str
    steps_taken: int = 0
    actions: list[AiAction] = field(default_factory=list)
    aborted_reason: str | None = None
    protocol_used: str = ""
    audit_dir: str | None = None
    model_calls: int = 0


_CHAT_COMPLETIONS_OPTIONAL_KEYS = ("temperature", "max_tokens", "response_format")
_RESPONSES_OPTIONAL_KEYS = ("max_output_tokens",)


def _redact_secret(text: str, *secrets: str) -> str:
    """Mask any accidental occurrence of API keys or ciphertexts in user-facing or log text."""
    result = str(text or "")
    for secret in secrets:
        token = str(secret or "").strip()
        if token and token in result:
            result = result.replace(token, "***")
    return result


def _strip_optional_params(payload: dict[str, Any], protocol_key: str) -> dict[str, Any] | None:
    """Strip optional sampling/token parameters for HTTP 400 compatibility retry."""
    optional_keys = (
        _RESPONSES_OPTIONAL_KEYS
        if protocol_key == "responses"
        else _CHAT_COMPLETIONS_OPTIONAL_KEYS
    )
    stripped = {key: val for key, val in payload.items() if key not in optional_keys}
    if len(stripped) == len(payload):
        return None
    return stripped


def _post_ai_json(
    *,
    endpoint: str,
    protocol_key: str,
    payload: dict[str, Any],
    api_key: str,
    timeout_sec: float,
    http_post: Callable[..., Any],
    retry_on_400: bool = True,
) -> tuple[Any | None, int, bool, Exception | None]:
    """POST JSON payload to an AI endpoint, retrying once without optional params on HTTP 400."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        response = http_post(
            endpoint,
            json=payload,
            headers=headers,
            timeout=timeout_sec,
        )
    except Exception as exc:
        return None, 0, False, exc

    status_code = int(getattr(response, "status_code", 0) or 0)
    if status_code == 400 and retry_on_400:
        fallback_payload = _strip_optional_params(payload, protocol_key)
        if fallback_payload is not None:
            try:
                response = http_post(
                    endpoint,
                    json=fallback_payload,
                    headers=headers,
                    timeout=timeout_sec,
                )
            except Exception as exc:
                return None, 0, True, exc
            status_code = int(getattr(response, "status_code", 0) or 0)
            return response, status_code, True, None

    return response, status_code, False, None


def _sanitize_url_for_log(url: str) -> str:
    """Strip query parameters and credentials before writing URL into audit logs."""
    try:
        parts = urlsplit(str(url or "").strip())
        netloc = parts.hostname or ""
        if parts.port:
            netloc = f"{netloc}:{parts.port}"
        return urlunsplit((parts.scheme, netloc, parts.path, "", ""))
    except Exception:
        return "<invalid-url>"


def resolve_endpoint_and_protocol(api_url: str, protocol: str = PROTOCOL_AUTO) -> tuple[str, str]:
    """Resolve full endpoint URL and normalized protocol ('chat_completions' or 'responses')."""
    base = str(api_url or "").strip().rstrip("/")
    if not base:
        raise ValueError("AI API 地址为空")

    proto_raw = str(protocol or PROTOCOL_AUTO).strip()
    proto_lower = proto_raw.lower()
    url_lower = base.lower()

    if proto_raw == PROTOCOL_RESPONSES or proto_lower in ("responses", "openai responses"):
        endpoint = base if url_lower.endswith("/responses") else f"{base}/responses"
        return endpoint, "responses"

    if proto_raw == PROTOCOL_CHAT_COMPLETIONS or proto_lower in (
        "chat_completions",
        "chat completions",
        "openai chat completions",
    ):
        endpoint = base if url_lower.endswith("/chat/completions") else f"{base}/chat/completions"
        return endpoint, "chat_completions"

    # Auto-detect from URL suffix; default to Chat Completions.
    if url_lower.endswith("/responses"):
        return base, "responses"
    if url_lower.endswith("/chat/completions"):
        return base, "chat_completions"
    return f"{base}/chat/completions", "chat_completions"


def build_chat_completions_payload(
    model: str,
    system_prompt: str,
    user_prompt: str,
    image_b64: str,
) -> dict[str, Any]:
    """Build OpenAI Chat Completions multimodal request payload."""
    return {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 512,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                    },
                ],
            },
        ],
    }


def build_responses_payload(
    model: str,
    system_prompt: str,
    user_prompt: str,
    image_b64: str,
) -> dict[str, Any]:
    """Build OpenAI Responses API multimodal request payload."""
    return {
        "model": model,
        "instructions": system_prompt,
        "max_output_tokens": 512,
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": user_prompt},
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{image_b64}",
                    },
                ],
            }
        ],
    }


def build_chat_completions_probe_payload(model: str) -> dict[str, Any]:
    """Build minimal low-token text-only Chat Completions connectivity probe payload."""
    return {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 16,
        "messages": [
            {"role": "system", "content": "请仅回复 OK"},
            {"role": "user", "content": "ping"},
        ],
    }


def build_responses_probe_payload(model: str) -> dict[str, Any]:
    """Build minimal low-token text-only Responses API connectivity probe payload."""
    return {
        "model": model,
        "instructions": "请仅回复 OK",
        "max_output_tokens": 16,
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "ping"},
                ],
            }
        ],
    }


def _resolve_probe_timeout(raw_timeout: Any, config_timeout: Any, default: float = 20.0) -> float:
    for candidate in (raw_timeout, config_timeout):
        if candidate is None or isinstance(candidate, bool):
            continue
        try:
            parsed = float(candidate)
        except (TypeError, ValueError):
            continue
        if math.isfinite(parsed) and parsed > 0.0:
            return max(1.0, parsed)
    return default


def _format_probe_http_error(status_code: int, proto_label: str) -> str:
    if status_code in (401, 403):
        return f"鉴权失败（HTTP {status_code}），请检查 AI API Key 与模型权限"
    if status_code == 404:
        return f"接口地址不存在（HTTP 404），请检查 AI API 地址或接口协议（当前：{proto_label}）"
    if status_code == 400:
        return f"请求参数被拒绝（HTTP 400），请检查模型名称与接口协议（当前：{proto_label}）"
    if status_code == 429:
        return "请求频率超限或额度不足（HTTP 429），请稍后重试"
    return f"AI 接口请求失败（HTTP {status_code}，协议：{proto_label}）"


def test_ai_recovery_connection(
    config: dict[str, Any] | None = None,
    *,
    http_post: Callable[..., Any] = requests.post,
    timeout: float | None = None,
) -> tuple[bool, str]:
    """Probe AI fault-recovery endpoint connectivity with a minimal text-only request."""
    merged: dict[str, Any] = dict(DEFAULT_AI_RECOVERY_CONFIG)
    source = get_ai_recovery_config() if config is None else config
    if isinstance(source, dict):
        merged.update(source)

    enabled = bool(merged.get(KEY_AI_ENABLED, False))
    api_url = str(merged.get(KEY_AI_API_URL, "") or "").strip()
    raw_api_key = str(merged.get(KEY_AI_API_KEY, "") or "").strip()
    api_key = unprotect_secret(raw_api_key)
    model = str(merged.get(KEY_AI_MODEL, "") or "").strip()
    protocol = str(merged.get(KEY_AI_PROTOCOL, PROTOCOL_AUTO) or PROTOCOL_AUTO).strip()
    timeout_sec = _resolve_probe_timeout(timeout, merged.get(KEY_AI_TIMEOUT_SEC), default=20.0)

    if not api_url and not model:
        return False, "未配置 AI API 地址和模型名称，请先在「智能故障恢复」设置中填写"
    if not api_url:
        return False, "未配置 AI API 地址，请先在「智能故障恢复」设置中填写"
    if not model:
        return False, "未配置 AI 模型名称，请先在「智能故障恢复」设置中填写"

    try:
        endpoint, protocol_key = resolve_endpoint_and_protocol(api_url, protocol)
    except ValueError as exc:
        return False, _redact_secret(str(exc), api_key, raw_api_key)

    parsed_url = urlsplit(endpoint)
    if parsed_url.scheme.lower() not in ("http", "https") or not parsed_url.hostname:
        return False, "AI API 地址格式无效，需以 http:// 或 https:// 开头"

    proto_label = (
        PROTOCOL_RESPONSES if protocol_key == "responses" else PROTOCOL_CHAT_COMPLETIONS
    )
    payload = (
        build_responses_probe_payload(model)
        if protocol_key == "responses"
        else build_chat_completions_probe_payload(model)
    )

    safe_endpoint = _sanitize_url_for_log(endpoint)
    started = time.monotonic()
    response, status_code, _retried, exc = _post_ai_json(
        endpoint=endpoint,
        protocol_key=protocol_key,
        payload=payload,
        api_key=api_key,
        timeout_sec=timeout_sec,
        http_post=http_post,
        retry_on_400=True,
    )
    elapsed_ms = max(0, int(round((time.monotonic() - started) * 1000)))

    if exc is not None:
        logger.warning(
            f"AI 连通性检测请求异常 ({type(exc).__name__}, protocol={protocol_key}, endpoint={safe_endpoint})"
        )
        if isinstance(exc, requests.Timeout):
            return False, f"AI 接口连接超时（{timeout_sec:g}s，协议：{proto_label}）"
        return False, f"AI 接口连接异常（{type(exc).__name__}，协议：{proto_label}）"

    if not (200 <= status_code < 300):
        logger.warning(
            f"AI 连通性检测失败 (HTTP {status_code}, protocol={protocol_key}, endpoint={safe_endpoint})"
        )
        return False, _redact_secret(_format_probe_http_error(status_code, proto_label), api_key, raw_api_key)

    try:
        response_json = response.json()
    except Exception as parse_exc:
        logger.warning(
            f"AI 连通性检测响应非 JSON ({type(parse_exc).__name__}, protocol={protocol_key})"
        )
        return False, f"AI 响应非合法 JSON（{type(parse_exc).__name__}，协议：{proto_label}）"

    try:
        extract_response_text(response_json, protocol_key)
    except ValueError as extract_exc:
        return False, _redact_secret(f"AI 响应格式异常：{extract_exc}", api_key, raw_api_key)

    if not enabled:
        msg = (
            "接口连通正常（当前 AI 兜底开关未开启，如需生效请在设置中开启）"
            f"｜协议：{proto_label}，模型：{model}，耗时 {elapsed_ms}ms"
        )
        return True, _redact_secret(msg, api_key, raw_api_key)

    msg = f"接口连通正常（协议：{proto_label}，模型：{model}，耗时 {elapsed_ms}ms）"
    return True, _redact_secret(msg, api_key, raw_api_key)


def extract_response_text(data: Any, protocol_key: str) -> str:
    """Extract raw model text from either Chat Completions or Responses JSON response."""
    if not isinstance(data, dict):
        raise ValueError("AI 响应体不是合法 JSON 对象")

    if protocol_key == "responses":
        top_text = data.get("output_text")
        if isinstance(top_text, str) and top_text.strip():
            return top_text.strip()
        output = data.get("output")
        if isinstance(output, list):
            parts: list[str] = []
            for item in output:
                if not isinstance(item, dict):
                    continue
                content = item.get("content")
                if not isinstance(content, list):
                    continue
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    block_type = str(block.get("type") or "").strip().lower()
                    if block_type in ("output_text", "text", ""):
                        text_val = block.get("text")
                        if isinstance(text_val, str) and text_val.strip():
                            parts.append(text_val.strip())
            if parts:
                return "\n".join(parts)
        raise ValueError("Responses 响应缺少 output_text 或 output[].content[] 文本")

    # OpenAI Chat Completions format
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("Chat Completions 响应缺少 choices")
    first = choices[0]
    if not isinstance(first, dict):
        raise ValueError("Chat Completions choices[0] 格式错误")
    message = first.get("message")
    if not isinstance(message, dict):
        raise ValueError("Chat Completions 响应缺少 message")
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                text_val = block.get("text")
                if isinstance(text_val, str) and text_val.strip():
                    parts.append(text_val.strip())
        if parts:
            return "\n".join(parts)
    raise ValueError("Chat Completions 响应内容为空")


def _parse_finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{field_name} 必须是数值")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} 无法解析为数值") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{field_name} 必须是有限数值")
    return parsed


def parse_and_validate_action(raw_text: str) -> AiAction:
    """Parse strict JSON text and enforce all hard safety guardrails."""
    text = str(raw_text or "").strip()
    if not text:
        raise ValueError("模型返回为空")

    payload: Any = None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        match = _CODE_FENCE_RE.search(text)
        if not match:
            raise ValueError("模型返回不是合法 JSON")
        try:
            payload = json.loads(match.group(1))
        except json.JSONDecodeError as exc:
            raise ValueError("代码块内不是合法 JSON") from exc

    if not isinstance(payload, dict):
        raise ValueError("AI 决策 JSON 顶层必须是对象")

    risk_level = str(payload.get("risk_level", "safe") or "").strip().lower()
    reason = str(payload.get("reason", "") or "").strip()
    diagnosis = str(payload.get("diagnosis", "") or "").strip()

    if risk_level == "high_risk":
        raise ValueError(f"高风险熔断: {reason or '模型判定为 high_risk'}")
    if risk_level not in SAFE_RISK_LEVELS:
        raise ValueError(f"非法风险等级: {risk_level}")

    action = str(payload.get("action", "") or "").strip().lower()
    if action not in ALLOWED_ACTIONS:
        raise ValueError(f"非法动作不在白名单中: {action}")

    confidence: float | None = None
    if payload.get("confidence") is not None:
        confidence = _parse_finite_float(payload.get("confidence"), "confidence")

    x_val: float | None = None
    y_val: float | None = None
    key_val: str | None = None
    seconds_val: float | None = None

    if action == "click":
        x_val = _parse_finite_float(payload.get("x"), "x")
        y_val = _parse_finite_float(payload.get("y"), "y")
        if not (COORD_MIN <= x_val <= COORD_MAX and COORD_MIN <= y_val <= COORD_MAX):
            raise ValueError(
                f"点击坐标越界 ({x_val:.4f}, {y_val:.4f})，允许范围 [{COORD_MIN}, {COORD_MAX}]"
            )
    elif action == "press_key":
        key_raw = payload.get("key")
        if not isinstance(key_raw, str):
            raise ValueError("press_key 缺少字符串 key")
        key_val = key_raw.strip().lower()
        if key_val not in ALLOWED_KEYS:
            raise ValueError(f"按键不在安全白名单中: {key_val}")
    elif action == "wait":
        seconds_val = _parse_finite_float(payload.get("seconds"), "seconds")
        if not (0.0 < seconds_val <= MAX_WAIT_SECONDS):
            raise ValueError(f"wait 秒数越界 ({seconds_val})，允许范围 (0, {MAX_WAIT_SECONDS}]")

    return AiAction(
        action=action,
        reason=reason,
        risk_level=risk_level,
        x=x_val,
        y=y_val,
        key=key_val,
        seconds=seconds_val,
        diagnosis=diagnosis,
        confidence=confidence,
    )


def _is_cancelled(check_cancelled: Callable[[], Any] | None) -> bool:
    if check_cancelled is None:
        return False
    return bool(check_cancelled())


class AiFaultHealer:
    """Multimodal AI visual fault healer with strict whitelist, bounds, and verification guardrails."""

    def __init__(
        self,
        *,
        api_url: str,
        api_key: str,
        model: str,
        protocol: str = PROTOCOL_AUTO,
        max_steps: int = 5,
        timeout_sec: float = 20.0,
        settle_delay_sec: float = 0.5,
        http_post: Callable[..., Any] = requests.post,
        frame_encoder: Callable[..., str | None] = encode_frame_jpeg_base64,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._api_url = str(api_url or "").strip()
        self._api_key = unprotect_secret(api_key)
        self._model = str(model or "").strip()
        self._protocol = str(protocol or PROTOCOL_AUTO).strip()
        self._max_steps = max(1, int(max_steps))
        self._timeout_sec = max(1.0, float(timeout_sec))
        self._settle_delay_sec = max(0.0, float(settle_delay_sec))
        self._http_post = http_post
        self._frame_encoder = frame_encoder
        self._clock = clock

    def __repr__(self) -> str:
        return (
            f"AiFaultHealer(api_url={_sanitize_url_for_log(self._api_url)!r}, "
            f"model={self._model!r}, protocol={self._protocol!r}, max_steps={self._max_steps})"
        )

    def _build_user_prompt(
        self,
        task_name: str,
        expected_state: str,
        step: int,
        recent_events: list[str] | None,
        history: list[dict[str, Any]],
    ) -> str:
        lines = [
            f"当前任务：{task_name}",
            f"预期可继续状态：{expected_state}",
            f"当前恢复步数：第 {step}/{self._max_steps} 步",
        ]
        if recent_events:
            tail = [str(item) for item in recent_events[-8:]]
            lines.append("最近事件：\n- " + "\n- ".join(tail))
        if history:
            lines.append("已执行的恢复尝试：" + json.dumps(history[-5:], ensure_ascii=False))
        lines.append("请观察截图并输出下一步唯一安全 JSON 决策。")
        return "\n".join(lines)

    def _request_action(
        self,
        endpoint: str,
        protocol_key: str,
        user_prompt: str,
        image_b64: str,
    ) -> tuple[AiAction | None, str | None, str | None]:
        """Send multimodal request and return (action, raw_text, error_reason)."""
        if protocol_key == "responses":
            payload = build_responses_payload(self._model, _SYSTEM_PROMPT, user_prompt, image_b64)
        else:
            payload = build_chat_completions_payload(self._model, _SYSTEM_PROMPT, user_prompt, image_b64)

        response, status_code, _retried, exc = _post_ai_json(
            endpoint=endpoint,
            protocol_key=protocol_key,
            payload=payload,
            api_key=self._api_key,
            timeout_sec=self._timeout_sec,
            http_post=self._http_post,
            retry_on_400=True,
        )
        if exc is not None:
            logger.warning(f"AI 恢复请求异常 ({type(exc).__name__}, protocol={protocol_key})")
            return None, None, f"AI 请求异常: {type(exc).__name__}"

        if not (200 <= status_code < 300):
            logger.warning(f"AI 恢复请求失败 (HTTP {status_code}, protocol={protocol_key})")
            return None, None, f"AI 请求失败: HTTP {status_code}"

        try:
            response_json = response.json()
        except Exception as exc:
            logger.warning(f"AI 恢复响应非 JSON ({type(exc).__name__})")
            return None, None, f"AI 响应非合法 JSON: {type(exc).__name__}"

        try:
            raw_text = extract_response_text(response_json, protocol_key)
        except ValueError as exc:
            return None, None, str(exc)

        try:
            action = parse_and_validate_action(raw_text)
        except ValueError as exc:
            return None, raw_text, str(exc)

        return action, raw_text, None

    def _write_audit_artifacts(
        self,
        audit_dir: Path | None,
        session_id: str,
        step: int,
        image_b64: str | None,
        record: dict[str, Any],
    ) -> None:
        if audit_dir is None:
            return
        try:
            audit_dir.mkdir(parents=True, exist_ok=True)
            if image_b64:
                img_path = audit_dir / f"{session_id}_step_{step:02d}.jpg"
                img_path.write_bytes(base64.b64decode(image_b64))
            json_path = audit_dir / f"{session_id}_step_{step:02d}.json"
            json_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.warning(f"写入 AI 恢复审计记录失败 ({type(exc).__name__})")

    @staticmethod
    def _interruptible_wait(
        seconds: float,
        wait_fn: Callable[[float], Any],
        check_cancelled: Callable[[], Any],
        is_human_intervening: Callable[[], bool] | None,
    ) -> str | None:
        """Sleep in short slices while checking cancellation and human preemption."""
        remaining = max(0.0, float(seconds))
        while remaining > 0.0:
            if _is_cancelled(check_cancelled):
                return "cancelled"
            if is_human_intervening is not None and bool(is_human_intervening()):
                return "human_input_detected"
            chunk = min(0.25, remaining)
            wait_fn(chunk)
            remaining -= chunk
        if _is_cancelled(check_cancelled):
            return "cancelled"
        if is_human_intervening is not None and bool(is_human_intervening()):
            return "human_input_detected"
        return None

    def heal(
        self,
        task_name: str,
        expected_state: str,
        capture_frame: Callable[[], Any],
        execute_click: Callable[[float, float], Any],
        execute_key: Callable[[str], Any],
        refocus_game: Callable[[], Any],
        verify_resumable: Callable[[Any], bool],
        check_cancelled: Callable[[], Any],
        recent_events: list[str] | None = None,
        run_dir: str | Path | None = None,
        *,
        wait_fn: Callable[[float], Any] | None = None,
        is_human_intervening: Callable[[], bool] | None = None,
        on_automation_input: Callable[[], Any] | None = None,
        on_ai_start: Callable[[], Any] | None = None,
    ) -> AiRecoveryResult:
        """Run bounded multimodal visual recovery loop with independent task verification."""
        sleep_fn = wait_fn or time.sleep
        audit_dir = (Path(run_dir) / "ai_recovery") if run_dir is not None else None
        audit_dir_str = str(audit_dir) if audit_dir is not None else None

        if _is_cancelled(check_cancelled):
            return AiRecoveryResult(
                recovered=False,
                reason="任务已取消，终止 AI 故障恢复",
                aborted_reason="cancelled",
                audit_dir=audit_dir_str,
            )
        if is_human_intervening is not None and bool(is_human_intervening()):
            return AiRecoveryResult(
                recovered=False,
                reason="检测到人工键鼠介入，终止 AI 故障恢复",
                aborted_reason="human_input_detected",
                audit_dir=audit_dir_str,
            )

        if not self._api_url or not self._model:
            return AiRecoveryResult(
                recovered=False,
                reason="AI API 地址或模型名称未配置",
                aborted_reason="misconfigured",
                audit_dir=audit_dir_str,
            )

        try:
            endpoint, protocol_key = resolve_endpoint_and_protocol(self._api_url, self._protocol)
        except ValueError as exc:
            return AiRecoveryResult(
                recovered=False,
                reason=str(exc),
                aborted_reason="misconfigured",
                audit_dir=audit_dir_str,
            )

        frame = capture_frame()
        if frame is None:
            return AiRecoveryResult(
                recovered=False,
                reason="无法获取当前游戏截图，终止 AI 恢复",
                aborted_reason="frame_unavailable",
                protocol_used=protocol_key,
                audit_dir=audit_dir_str,
            )

        if bool(verify_resumable(frame)):
            return AiRecoveryResult(
                recovered=True,
                reason="当前画面已满足原任务恢复条件，无需 AI 介入",
                steps_taken=0,
                protocol_used=protocol_key,
                audit_dir=audit_dir_str,
                model_calls=0,
            )

        session_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        actions: list[AiAction] = []
        history: list[dict[str, Any]] = []
        steps_taken = 0
        model_calls = 0
        safe_endpoint = _sanitize_url_for_log(endpoint)

        for step in range(1, self._max_steps + 1):
            if _is_cancelled(check_cancelled):
                return AiRecoveryResult(
                    recovered=False,
                    reason="任务已取消，终止 AI 恢复",
                    steps_taken=steps_taken,
                    actions=actions,
                    aborted_reason="cancelled",
                    protocol_used=protocol_key,
                    audit_dir=audit_dir_str,
                    model_calls=model_calls,
                )
            if is_human_intervening is not None and bool(is_human_intervening()):
                return AiRecoveryResult(
                    recovered=False,
                    reason="检测到人工键鼠介入，终止 AI 恢复",
                    steps_taken=steps_taken,
                    actions=actions,
                    aborted_reason="human_input_detected",
                    protocol_used=protocol_key,
                    audit_dir=audit_dir_str,
                    model_calls=model_calls,
                )

            image_b64 = self._frame_encoder(frame)
            if not image_b64:
                return AiRecoveryResult(
                    recovered=False,
                    reason="截图编码失败，终止 AI 恢复",
                    steps_taken=steps_taken,
                    actions=actions,
                    aborted_reason="encode_failed",
                    protocol_used=protocol_key,
                    audit_dir=audit_dir_str,
                    model_calls=model_calls,
                )

            user_prompt = self._build_user_prompt(
                task_name=task_name,
                expected_state=expected_state,
                step=step,
                recent_events=recent_events,
                history=history,
            )
            if model_calls == 0 and on_ai_start is not None:
                on_ai_start()
            model_calls += 1
            action, raw_text, error_reason = self._request_action(
                endpoint=endpoint,
                protocol_key=protocol_key,
                user_prompt=user_prompt,
                image_b64=image_b64,
            )

            audit_record: dict[str, Any] = {
                "timestamp": datetime.now().isoformat(),
                "task_name": task_name,
                "expected_state": expected_state,
                "step": step,
                "protocol": protocol_key,
                "endpoint": safe_endpoint,
                "model": self._model,
                "action": action.to_dict() if action is not None else None,
                "error": error_reason,
                "raw_text_preview": (raw_text[:500] if isinstance(raw_text, str) else None),
            }

            if error_reason is not None or action is None:
                audit_record["status"] = "aborted_guardrail"
                self._write_audit_artifacts(audit_dir, session_id, step, image_b64, audit_record)
                return AiRecoveryResult(
                    recovered=False,
                    reason=error_reason or "AI 决策未通过安全护栏",
                    steps_taken=steps_taken,
                    actions=actions,
                    aborted_reason="guardrail_rejected",
                    protocol_used=protocol_key,
                    audit_dir=audit_dir_str,
                    model_calls=model_calls,
                )

            actions.append(action)

            if action.action == "abort":
                audit_record["status"] = "aborted_by_ai"
                self._write_audit_artifacts(audit_dir, session_id, step, image_b64, audit_record)
                return AiRecoveryResult(
                    recovered=False,
                    reason=action.reason or "AI 判定当前画面不可安全恢复",
                    steps_taken=steps_taken,
                    actions=actions,
                    aborted_reason="ai_abort",
                    protocol_used=protocol_key,
                    audit_dir=audit_dir_str,
                    model_calls=model_calls,
                )

            # Re-check cancellation and human preemption after the network call before touching input.
            if _is_cancelled(check_cancelled):
                audit_record["status"] = "cancelled_before_execute"
                self._write_audit_artifacts(audit_dir, session_id, step, image_b64, audit_record)
                return AiRecoveryResult(
                    recovered=False,
                    reason="收到 AI 决策前任务已取消",
                    steps_taken=steps_taken,
                    actions=actions,
                    aborted_reason="cancelled",
                    protocol_used=protocol_key,
                    audit_dir=audit_dir_str,
                    model_calls=model_calls,
                )
            if is_human_intervening is not None and bool(is_human_intervening()):
                audit_record["status"] = "human_preempted_before_execute"
                self._write_audit_artifacts(audit_dir, session_id, step, image_b64, audit_record)
                return AiRecoveryResult(
                    recovered=False,
                    reason="AI 思考期间检测到人工键鼠介入，已取消执行",
                    steps_taken=steps_taken,
                    actions=actions,
                    aborted_reason="human_input_detected",
                    protocol_used=protocol_key,
                    audit_dir=audit_dir_str,
                    model_calls=model_calls,
                )

            steps_taken += 1
            if action.action == "click":
                assert action.x is not None and action.y is not None
                if on_automation_input is not None:
                    on_automation_input()
                execute_click(action.x, action.y)
                if on_automation_input is not None:
                    on_automation_input()
            elif action.action == "press_key":
                assert action.key is not None
                if on_automation_input is not None:
                    on_automation_input()
                execute_key(action.key)
                if on_automation_input is not None:
                    on_automation_input()
            elif action.action == "refocus_game":
                refocus_game()
            elif action.action == "wait":
                assert action.seconds is not None
                interrupted = self._interruptible_wait(
                    action.seconds, sleep_fn, check_cancelled, is_human_intervening
                )
                if interrupted is not None:
                    audit_record["status"] = f"interrupted_during_wait:{interrupted}"
                    self._write_audit_artifacts(audit_dir, session_id, step, image_b64, audit_record)
                    return AiRecoveryResult(
                        recovered=False,
                        reason="AI 等待期间被人工取消或介入",
                        steps_taken=steps_taken,
                        actions=actions,
                        aborted_reason=interrupted,
                        protocol_used=protocol_key,
                        audit_dir=audit_dir_str,
                        model_calls=model_calls,
                    )
            elif action.action == "ready_to_resume":
                # Never trust AI alone; verify independently on a fresh frame below.
                pass

            if action.action in ("click", "press_key", "refocus_game") and self._settle_delay_sec > 0.0:
                interrupted = self._interruptible_wait(
                    self._settle_delay_sec, sleep_fn, check_cancelled, is_human_intervening
                )
                if interrupted is not None:
                    audit_record["status"] = f"interrupted_after_execute:{interrupted}"
                    self._write_audit_artifacts(audit_dir, session_id, step, image_b64, audit_record)
                    return AiRecoveryResult(
                        recovered=False,
                        reason="AI 动作后检测到人工取消或介入",
                        steps_taken=steps_taken,
                        actions=actions,
                        aborted_reason=interrupted,
                        protocol_used=protocol_key,
                        audit_dir=audit_dir_str,
                        model_calls=model_calls,
                    )

            next_frame = capture_frame()
            verified = bool(next_frame is not None and verify_resumable(next_frame))
            audit_record["verified_resumable"] = verified
            audit_record["status"] = "recovered" if verified else "executed_pending_verify"
            self._write_audit_artifacts(audit_dir, session_id, step, image_b64, audit_record)

            history.append(
                {
                    "step": step,
                    "action": action.action,
                    "reason": action.reason,
                    "verified_resumable": verified,
                }
            )

            if verified:
                return AiRecoveryResult(
                    recovered=True,
                    reason=action.reason or f"AI 经 {steps_taken} 步操作并通过原任务视觉复核",
                    steps_taken=steps_taken,
                    actions=actions,
                    protocol_used=protocol_key,
                    audit_dir=audit_dir_str,
                    model_calls=model_calls,
                )

            if next_frame is None:
                return AiRecoveryResult(
                    recovered=False,
                    reason="执行 AI 动作后无法获取画面，终止恢复",
                    steps_taken=steps_taken,
                    actions=actions,
                    aborted_reason="frame_unavailable",
                    protocol_used=protocol_key,
                    audit_dir=audit_dir_str,
                    model_calls=model_calls,
                )
            frame = next_frame

        return AiRecoveryResult(
            recovered=False,
            reason=f"AI 已执行 {steps_taken} 步仍未通过原任务视觉复核",
            steps_taken=steps_taken,
            actions=actions,
            aborted_reason="max_steps_exceeded",
            protocol_used=protocol_key,
            audit_dir=audit_dir_str,
            model_calls=model_calls,
        )
