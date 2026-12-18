from .base import Task, echo_rate, read_jsonl, write_jsonl
from .codenet_repair import CodeNetRepair
from .text2sql import Text2SQL
from .toolcall import ToolCall
from .translation import Translation

TASKS: dict[str, type[Task]] = {"text2sql": Text2SQL, "translation": Translation, "toolcall": ToolCall,
                                "codenet_repair": CodeNetRepair}
