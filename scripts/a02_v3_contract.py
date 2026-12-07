"""Keep the frozen C0 decoder's original contract import bound to Action's contract."""

import sys

from projects.action.contracts import a02_v3_contract
from projects.action.contracts.a02_v3_contract import ANALYSIS_CLASSES as ANALYSIS_CLASSES
from projects.action.contracts.a02_v3_contract import CLAIM_AXES as CLAIM_AXES
from projects.action.contracts.a02_v3_contract import CLOSE as CLOSE
from projects.action.contracts.a02_v3_contract import EXPOSED_OPERATIONS as EXPOSED_OPERATIONS
from projects.action.contracts.a02_v3_contract import MEASUREMENT_LEVELS as MEASUREMENT_LEVELS
from projects.action.contracts.a02_v3_contract import NONE as NONE
from projects.action.contracts.a02_v3_contract import OPEN as OPEN
from projects.action.contracts.a02_v3_contract import RELATIONSHIP_LEVELS as RELATIONSHIP_LEVELS
from projects.action.contracts.a02_v3_contract import TOOL_NAME as TOOL_NAME
from projects.action.contracts.a02_v3_contract import normalize_action as normalize_action
from projects.action.contracts.a02_v3_contract import observation_ids as observation_ids
from projects.action.contracts.a02_v3_contract import parse_action as parse_action

sys.modules[__name__] = a02_v3_contract
