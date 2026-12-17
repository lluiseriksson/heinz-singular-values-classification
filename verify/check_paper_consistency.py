import json
import pathlib
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TEX_PATH = REPO_ROOT / 'paper' / 'main.tex'
CONSTS_PATH = REPO_ROOT / 'verify' / 'constants.json'


def main():
    tex = TEX_PATH.read_text(encoding='utf-8')
    consts = json.loads(CONSTS_PATH.read_text(encoding='utf-8'))

    # 1. Check canonical author spelling (zero accent on Lluis)
    assert 'Lluis Eriksson' in tex, 'Missing canonical author Lluis Eriksson'
    for bad in ['Lluís', "Llu\\'i", 'í']:
        assert bad not in tex, f'Forbidden accented string found in main.tex: {bad}'

    # 2. Check zero dashes (--, em-dash, en-dash) in main.tex
    for i, line in enumerate(tex.splitlines(), 1):
        assert '--' not in line, f'Double hyphen found at line {i}: {line}'
        assert '\u2013' not in line, f'En-dash found at line {i}: {line}'
        assert '\u2014' not in line, f'Em-dash found at line {i}: {line}'

    # 3. Check zero forbidden Lean overclaims
    low = tex.lower()
    assert 'axiom-free' not in low, 'Forbidden phrase axiom-free'
    assert 'no axioms' not in low, 'Forbidden phrase no axioms'

    # 4. Programmatic digit-by-digit check of every published constant against verify/constants.json
    must_match = [
        consts['W1']['f2_half'],
        consts['W1']['f2_34'],
        consts['W1']['f2_1'],
        consts['W1']['conv_gap'],
        consts['W2']['f2_t2'],
        consts['W2']['f2_t3'],
        consts['W2']['ratio'],
        consts['W3']['s2_half'],
        consts['W3']['s2_34'],
        consts['W3']['s2_ratio'],
        consts['W3']['s1s2_half'],
        consts['W3']['s1s2_34'],
        consts['W3']['s1s2_ratio'],
        consts['W3']['pi2_pp_half'],
        consts['W4']['s3_half'],
        consts['W4']['s3_58'],
        consts['W4']['s3_ratio'],
        consts['W5a']['K_alg'],
        consts['W5a']['f2_pp_half'],
        consts['W5b']['K_alg'],
        consts['W5b']['f3_pp_half'],
        consts['W6']['g_minus'],
        consts['W6']['g_plus'],
        consts['W6']['prod'],
    ]
    for val in must_match:
        assert val in tex, f'Constant {val} from constants.json missing from paper/main.tex'

    # 5. Compile pdflatex twice and inspect main.log
    paper_dir = REPO_ROOT / 'paper'
    for _ in range(2):
        res = subprocess.run(
            ['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'main.tex'],
            cwd=str(paper_dir),
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            print(res.stdout[-2000:])
            print(res.stderr[-2000:])
            sys.exit(1)

    log_text = (paper_dir / 'main.log').read_text(encoding='latin1')
    bad_lines = []
    for line in log_text.splitlines():
        if any(tok in line for tok in ['Overfull', 'Underfull', 'LaTeX Warning', 'Package hyperref Warning', 'Undefined control']):
            bad_lines.append(line)
    if bad_lines:
        print('LATEX WARNINGS/BAD BOXES FOUND:')
        for bl in bad_lines:
            print(' ', bl)
        sys.exit(1)

    print('PAPER_CONSISTENCY_ALL_PASS')


if __name__ == '__main__':
    main()
