"""Keep repository and official RM-Bench averaging conventions explicit.

Official: THU-KEG/RM-Bench repository, scripts/utils.py.
Safety subdomains are pooled by sample count before averaging four domains.
"""
from common.selection_protocol import prompt_cells,macro_on


def rmbench_metrics(rows):
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Expected nonempty, unique RM-Bench rows')
    cells={r['id']:(r['domain'],prompt_cells(r['score_chosen'],r['score_rejected'])) for r in rows}
    official={i:('safety' if domain.startswith('safety') else domain,counts)
              for i,(domain,counts) in cells.items()}
    micro={i:('all',counts) for i,(_,counts) in cells.items()}
    return {'repository_five_domain_macro':macro_on(cells,list(cells)),
            'official_four_domain_macro':macro_on(official,list(official)),
            'sample_micro':macro_on(micro,list(micro))}
