"""Public entry points for the hand-composed journal schematics."""
from journal_schematics import (
    system, architecture, matched, generate, dependency_rows, tensor,
    board as radio_board, receiver as sdr, database as cylinder, net_icon as model_icon,
    backbone as stem_region, stage_detail,
)
STEMS=('cross_receiver_system','identification_pipeline','matched_tokenizers')
if __name__=='__main__':
    from build_tables import HERE
    generate(HERE/'figures')
