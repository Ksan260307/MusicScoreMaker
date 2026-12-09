"""Original compositions with Claude: plan → write → check → revise, rendered as a score.

  from msm.compose import ComposeRequest, compose
  out = compose(ComposeRequest(theme="雨上がりの朝の、少し切なくて前向きな曲", genre="jpop",
                               ensemble="song_piano", lyrics_mode="write", measures=32))
  score = build_score(out.result, out.parts)
"""

from .composer import (COMPOSITION_SCHEMA, ComposeOptions, CompositionOutcome, compose, composition_prompt,
                       recheck, sung_lyrics)
from .critique import Check, Critique, critique
from .plan import PLAN_SCHEMA, CompositionPlan, PlanPart, PlanSection
from .prompt import COMPOSE_SYSTEM, inspiration_of
from .request import ENSEMBLES, GENRES, LYRICS_MODES, ComposeRequest

__all__ = ["COMPOSITION_SCHEMA", "ComposeOptions", "CompositionOutcome", "compose", "composition_prompt", "recheck",
           "sung_lyrics",
           "Check", "Critique", "critique", "PLAN_SCHEMA", "CompositionPlan", "PlanPart", "PlanSection",
           "COMPOSE_SYSTEM", "inspiration_of", "ENSEMBLES", "GENRES", "LYRICS_MODES", "ComposeRequest"]
