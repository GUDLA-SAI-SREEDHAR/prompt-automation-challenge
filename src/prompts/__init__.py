"""Expert ChatPromptTemplate builders for Tasks 1, 2, and 3."""

from src.prompts.task1_prompt import DEFAULT_TASK1_QUESTION, build_task1_prompt
from src.prompts.task2_prompt import DEFAULT_TASK2_QUESTION, build_task2_prompt
from src.prompts.task3_prompt import DEFAULT_TASK3_QUESTION, build_task3_prompt

__all__ = [
    "DEFAULT_TASK1_QUESTION",
    "DEFAULT_TASK2_QUESTION",
    "DEFAULT_TASK3_QUESTION",
    "build_task1_prompt",
    "build_task2_prompt",
    "build_task3_prompt",
]
