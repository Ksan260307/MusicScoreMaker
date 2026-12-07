"""Arrangement with Claude: the analysis goes to Claude, the arrangement comes back as score parts.

  from msm.arrange import ArrangeRequest, arrange
  outcome = arrange(result, ArrangeRequest(instruction="ピアノソロに", instruments=["piano"], difficulty=2))
  score = build_score(outcome.result, outcome.parts)
"""

from .arrangement import (ARRANGEMENT_SCHEMA, Arrangement, CompiledArrangement, arrangement_result,
                          compile_arrangement)
from .claude import (DEFAULT_MODEL, AnthropicGenerator, ArrangeError, ArrangementOutcome, ArrangeOptions,
                     Generation, arrange)
from .context import summarize_analysis
from .prompt import SYSTEM_PROMPT, ArrangeRequest, build_user_message

__all__ = ["ARRANGEMENT_SCHEMA", "Arrangement", "CompiledArrangement", "arrangement_result", "compile_arrangement",
           "DEFAULT_MODEL", "AnthropicGenerator", "ArrangeError", "ArrangementOutcome", "ArrangeOptions", "Generation",
           "arrange", "summarize_analysis", "SYSTEM_PROMPT", "ArrangeRequest", "build_user_message"]
