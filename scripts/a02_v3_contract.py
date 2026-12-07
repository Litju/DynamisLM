"""Keep the frozen C0 decoder's original contract import bound to Action's contract."""

import sys

from projects.action.contracts import a02_v3_contract

sys.modules[__name__] = a02_v3_contract
