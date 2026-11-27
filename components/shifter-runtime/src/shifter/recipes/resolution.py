"""Resolve an artifact to a complete execution recipe."""
from .catalog import BUNDLED_RECIPES

def builtin_recipes():
    """Return declarations; implementations load only when a recipe is resolved."""
    return BUNDLED_RECIPES

def resolve_recipe(context,recipes=None):
    candidates=tuple(recipes) if recipes is not None else builtin_recipes()
    requested=context.profile.get('recipe','auto')
    eligible=[r for r in candidates if (requested=='auto' or r.id==requested) and r.supports(context)]
    if not eligible:raise ValueError(f'no compatible recipe for {context.artifact.architecture}: {requested}')
    plan=max(eligible,key=lambda x:x.priority).resolve(context)
    if dict(plan.modes)!=dict(context.artifact.modes):raise ValueError('recipe changed artifact modes')
    return plan
