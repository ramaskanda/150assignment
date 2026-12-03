import os

# LiteLLM otherwise downloads its model price list from GitHub on import.
# Use the copy bundled with the package: no network call at startup.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
