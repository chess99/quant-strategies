"""研究入口：第三方存量股份补偿的通用契约，尚未接入成熟账户。"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from quant_research.share_credits import (
    ELIGIBILITY_ROLE, RECOGNITION_POLICY, SETTLEMENT_BASIS, TAX_BASIS,
    normalize_events, calculate_credit,
)
