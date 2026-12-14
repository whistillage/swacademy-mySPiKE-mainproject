"""Build profiles from a prep version: prep/<version>/ -> profile/<version>_<method>/ (LLM profile design v1.3).

    python make_profiles.py data/<domain> --prep v1 --config configs/profile/<method>.json --stage <stage>

    <stage> = item_raw | item_llm | aux_raw | aux_llm | user_raw | user_llm | all

The command line takes only paths and the stage; every other setting lives in the config file
(design chapter 9). The output folder name is <prep version>_<config file name> (design 8.1).

all runs the six stages in the order above and stops at the first one that does not succeed
(generalization design 4.2). The text embeddings are a separate step, make_embeddings.py (embedding design).

Output (design chapter 8), <kind> = item | aux | user:
    profile/<version>_<method>/raw/item_raw_profiles.jsonl   {"item_idx", "item_id", "text", "review_spans"} per line
    profile/<version>_<method>/raw/aux_raw_profiles.jsonl    {"aux_idx", "aux_id", "text"} per line
    profile/<version>_<method>/raw/user_raw_profiles.jsonl   {"user_idx", "user_id", "text", "review_spans"} per line
    profile/<version>_<method>/llm/<kind>_llm_log.jsonl      one line per LLM answer or failure, appended
    profile/<version>_<method>/llm/<kind>_llm_profiles.jsonl {"<kind>_idx", "<kind>_id", "text"}, when all succeeded
    profile/<version>_<method>/meta.json                     prep hash, per-stage config / inputs / stats
    profile/<version>_<method>/profile.log                   progress lines

A finished stage (its output file exists) is skipped after checking it still matches the prep,
the config keys it used, its input files (and its prompt, or aux_raw's aux_items_word); the code never
deletes anything (design chapter 10). An unfinished LLM stage resumes from its log.

Standard library only (Python 3.10+) for the raw-profile stages. The LLM stages need openai and a
llama.cpp llama-server (OpenAI-compatible API), or, with a config of "backend": "claude", the anthropic
package and the Claude API (design 6.7).
"""

import subprocess  # noqa: F401  (tests patch mp.subprocess.run)
import sys

# The code is in profiles/ (settings, prompts, prep, raw, llm_server, generate, tracking, llm_stages, run). Every name is
# still available here, as make_profiles.<name>, for the other scripts and the tests. A test that replaces a name must do
# it in the module that looks it up (profiles.prompts.PROMPTS_DIR, profiles.llm_server.make_client).
from profiles.settings import *  # noqa: F401,F403
from profiles.prompts import *  # noqa: F401,F403
from profiles.prep import *  # noqa: F401,F403
from profiles.raw import *  # noqa: F401,F403
from profiles.llm_server import *  # noqa: F401,F403
from profiles.generate import *  # noqa: F401,F403
from profiles.tracking import *  # noqa: F401,F403
from profiles.llm_stages import *  # noqa: F401,F403
from profiles.run import *  # noqa: F401,F403
from profiles import llm_server
from profiles.run import main


def make_client(settings, http_client=None):
    """Looked up in profiles.llm_server when called, so replacing profiles.llm_server.make_client (the tests do)
    reaches the scripts that call make_profiles.make_client as well as the stages."""
    return llm_server.make_client(settings, http_client)


if __name__ == "__main__":
    sys.exit(main())
