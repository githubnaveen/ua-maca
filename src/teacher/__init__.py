"""Teacher scoring: Qwen2.5-3B-Instruct FP16 scorer + JSON repair."""

from src.teacher.scorer import (
    TEACHER_PROMPT,
    LocalQwenTeacher,
    build_teacher_cache,
    parse_teacher_json,
    permutation_variance_stats,
)

__all__ = [
    "TEACHER_PROMPT",
    "LocalQwenTeacher",
    "build_teacher_cache",
    "parse_teacher_json",
    "permutation_variance_stats",
]
