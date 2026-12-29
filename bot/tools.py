import ast
import asyncio
import inspect
import json
import logging
import math
import operator
import random
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Awaitable, Callable, Union
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

logger = logging.getLogger(__name__)

ToolHandler = Callable[..., Union[str, Awaitable[str]]]

_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]{0,63}$")
_MAX_RESULT_CHARS = 2000

_BIN_OPS: dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type, Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_ALLOWED_FUNCS: dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "min": min,
    "max": max,
}
_ALLOWED_CONSTS: dict[str, float] = {"pi": math.pi, "e": math.e}
_MAX_EXPRESSION_CHARS = 200
_MAX_AST_NODES = 60
_MAX_EXPONENT = 100
_WEEKDAYS = "一二三四五六日"

@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler

class ToolRegistry:
    """工具注册表：统一生成 function calling 描述、安全执行并兜底异常。"""

    def __init__(self, timeout_seconds: float = 8.0) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._timeout_seconds = timeout_seconds

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: ToolHandler,
    ) -> None:
        if not _NAME_PATTERN.match(name):
            raise ValueError(f"工具名不合法：{name}，只允许字母、数字、下划线和短横线")
        if name in self._tools:
            raise ValueError(f"工具已注册：{name}")
        if not callable(handler):
            raise TypeError("handler 必须可调用")
        self._tools[name] = ToolSpec(name=name, description=description, parameters=parameters, handler=handler)

    def tool(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
    ) -> Callable[[ToolHandler], ToolHandler]:
        """装饰器形式的注册入口，新增工具时在 build_default_registry 中叠加即可。"""
        def decorator(func: ToolHandler) -> ToolHandler:
            self.register(name, description, parameters, func)
            return func
        return decorator

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def describe(self) -> list[tuple[str, str]]:
        return [(tool.name, tool.description) for tool in self._tools.values()]

    def specs(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in self._tools.values()
        ]

    async def execute(self, name: str, raw_arguments: str) -> str:
        tool = self._tools.get(name)
        if tool is None:
            return f"工具调用失败：不存在名为 {name} 的工具。"
        try:
            arguments = json.loads(raw_arguments or "{}")
        except (json.JSONDecodeError, TypeError):
            return "工具调用失败：参数不是合法的 JSON。"
        if not isinstance(arguments, dict):
            return "工具调用失败：参数必须是 JSON 对象。"
        try:
            result = tool.handler(**arguments)
            if inspect.isawaitable(result):
                result = await asyncio.wait_for(result, timeout=self._timeout_seconds)
        except asyncio.TimeoutError:
            logger.warning("工具执行超时 name=%s", name)
            return "工具执行超时，请稍后再试。"
        except (ValueError, TypeError) as exc:
            # 参数类错误直接把原因反馈给模型，便于它修正后重试
            return f"工具调用失败：{exc}"
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("工具执行异常 name=%s", name)
            return "工具执行失败：内部错误。"
        if not isinstance(result, str):
            result = json.dumps(result, ensure_ascii=False, default=str)
        if len(result) > _MAX_RESULT_CHARS:
            result = result[:_MAX_RESULT_CHARS] + "…（结果过长已截断）"
        return result

def _eval_node(node: ast.AST, counter: list[int]) -> float:
    counter[0] += 1
    if counter[0] > _MAX_AST_NODES:
        raise ValueError("表达式过于复杂")
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, counter)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("表达式只能包含数字")
        return float(node.value)
    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError("不支持的一元运算符")
        return op(_eval_node(node.operand, counter))
    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise ValueError("不支持的运算符")
        left = _eval_node(node.left, counter)
        right = _eval_node(node.right, counter)
        if isinstance(node.op, ast.Pow):
            # 限制底数和指数，防止超大幂运算拖垮进程
            if abs(right) > _MAX_EXPONENT or abs(left) > 1e6:
                raise ValueError("幂运算的数值过大")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ValueError("除数不能为 0")
        if isinstance(node.op, ast.Pow) and left == 0 and right < 0:
            raise ValueError("除数不能为 0")
        value = op(left, right)
        if isinstance(value, complex) or not math.isfinite(value):
            raise ValueError("计算结果无效")
        return value
    if isinstance(node, ast.Name):
        if node.id in _ALLOWED_CONSTS:
            return _ALLOWED_CONSTS[node.id]
        raise ValueError(f"不支持的名称：{node.id}")
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS:
            raise ValueError("不支持的函数调用")
        if node.keywords:
            raise ValueError("函数不支持关键字参数")
        args = [_eval_node(arg, counter) for arg in node.args]
        if len(args) > 4:
            raise ValueError("函数参数过多")
        value = _ALLOWED_FUNCS[node.func.id](*args)
        if isinstance(value, complex) or not math.isfinite(value):
            raise ValueError("计算结果无效")
        return float(value)
    raise ValueError("表达式包含不支持的语法")

def safe_calculate(expression: str) -> float:
    """只解析白名单 AST 节点，不使用 eval/exec，用户输入无法变成可执行代码。"""
    if not isinstance(expression, str):
        raise ValueError("表达式必须是字符串")
    text = expression.strip()
    if not text:
        raise ValueError("表达式不能为空")
    if len(text) > _MAX_EXPRESSION_CHARS:
        raise ValueError(f"表达式长度不能超过 {_MAX_EXPRESSION_CHARS} 个字符")
    try:
        tree = ast.parse(text, mode="eval")
        result = _eval_node(tree, [0])
    except SyntaxError as exc:
        raise ValueError("表达式语法有误") from exc
    except ZeroDivisionError as exc:
        raise ValueError("除数不能为 0") from exc
    except (OverflowError, RecursionError) as exc:
        raise ValueError("表达式数值过大或嵌套过深") from exc
    if not math.isfinite(result):
        raise ValueError("计算结果无效")
    return result

def _format_number(value: float) -> str:
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.10g}"

def calculate(expression: str) -> str:
    result = safe_calculate(expression)
    return f"{expression.strip()} = {_format_number(result)}"

def get_current_time(timezone: str = "Asia/Shanghai") -> str:
    name = (timezone or "Asia/Shanghai").strip()
    try:
        tz = ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(f"未知时区：{name}，请传入 IANA 时区名，例如 Asia/Shanghai") from exc
    now = datetime.now(tz)
    offset = now.utcoffset()
    total_minutes = int(offset.total_seconds() // 60) if offset is not None else 0
    sign = "+" if total_minutes >= 0 else "-"
    hours, minutes = divmod(abs(total_minutes), 60)
    weekday = _WEEKDAYS[now.weekday()]
    return (
        f"{now.strftime('%Y-%m-%d %H:%M:%S')} 星期{weekday}"
        f"（{name}，UTC{sign}{hours:02d}:{minutes:02d}）"
    )

def roll_dice(count: int = 1, sides: int = 6) -> str:
    try:
        count_value = int(count)
        sides_value = int(sides)
    except (TypeError, ValueError) as exc:
        raise ValueError("count 和 sides 必须是整数") from exc
    if not 1 <= count_value <= 20:
        raise ValueError("count 取值范围为 1~20")
    if not 2 <= sides_value <= 1000:
        raise ValueError("sides 取值范围为 2~1000")
    results = [random.randint(1, sides_value) for _ in range(count_value)]
    return f"掷 {count_value} 个 {sides_value} 面骰子，点数：{results}，总和：{sum(results)}"

def build_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        name="get_current_time",
        description="查询指定时区的当前日期、时间和星期。用户问现在几点、今天几号、今天星期几时必须调用。",
        parameters={
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "description": "IANA 时区名，如 Asia/Shanghai、UTC、America/New_York，默认 Asia/Shanghai",
                }
            },
            "required": [],
        },
        handler=get_current_time,
    )
    registry.register(
        name="calculate",
        description=(
            "计算数学表达式并返回精确结果。支持 + - * / // % ** 和括号，"
            "以及 sqrt、abs、round、floor、ceil、log、log10、sin、cos、tan、min、max 函数和常量 pi、e。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "待计算的数学表达式，例如 (12.5 * 3 + 7) / 2 或 sqrt(2) * 10",
                }
            },
            "required": ["expression"],
        },
        handler=calculate,
    )
    registry.register(
        name="roll_dice",
        description="掷骰子，返回每次点数和总和。用户要求掷骰子、随机抽签决定时就调用。",
        parameters={
            "type": "object",
            "properties": {
                "count": {"type": "integer", "description": "骰子个数，1~20，默认 1"},
                "sides": {"type": "integer", "description": "每个骰子的面数，2~1000，默认 6"},
            },
            "required": [],
        },
        handler=roll_dice,
    )
    # 新增工具时在下方按同样格式追加 registry.register(...)，或直接用 @registry.tool(...) 装饰函数
    return registry
